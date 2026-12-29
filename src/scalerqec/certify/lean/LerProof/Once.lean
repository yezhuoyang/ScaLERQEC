import LerProof.LocalPrice
import LerProof.Walks
/-!
# The shares of the walks with the same reading

Each walk takes a share of the pattern of marks of one part: for each gap of that part, the odds of the run in the gap, divided by a
norm.  The norm is at least the sum of the odds of all runs that may stand in this gap.  So the shares of all walks with the same
reading add up to at most 1 (`Grid.Normed.once`), and this holds for both parts at once.

The next arc of the part may also follow without a gap.  This is why the norm has a 1 for the empty gap, and why a run has a norm for
the places between its arcs (`Plan.mids`).
-/
namespace LerProof
open DecoderProof

namespace Plan
variable (D : Plan)

/-- The walks with at most `n` runs from the door `s` to the place `z`. -/
def walks (z : Nat) : Nat → Nat → List (List Leg)
  | 0, s => if (D s).place = z then [[]] else []
  | n + 1, s => (if (D s).place = z then [[]] else []) ++ (D s).runs.flatMap fun r => (walks z n r.next).map (r :: ·)

variable {D}

theorem walks_go {z n s : Nat} {w : List Leg} (h : w ∈ D.walks z n s) : D.Goes z s w := by
  have stopped {s : Nat} {w : List Leg} (h : w ∈ if (D s).place = z then [[]] else []) : D.Goes z s w := by
    split at h
    · rw [List.mem_singleton.1 h]; assumption
    · simp at h
  induction n generalizing s w with
  | zero => exact stopped h
  | succ n ih =>
    rcases List.mem_append.1 h with h | h
    · exact stopped h
    · obtain ⟨r, hr, h⟩ := List.mem_flatMap.1 h
      obtain ⟨w', h', rfl⟩ := List.mem_map.1 h
      exact ⟨hr, ih h'⟩

/-- A sum over the walks, by the first run. -/
theorem rsum_walks (z n s : Nat) (f : List Leg → Rat) : rsum (D.walks z (n + 1) s) f
    = ind ((D s).place = z) * f [] + rsum (D s).runs fun r => rsum (D.walks z n r.next) fun w => f (r :: w) := by
  rw [walks, rsum_append, rsum_flatMap]
  congr 1
  · by_cases h : (D s).place = z
    · rw [if_pos h, ind_true h, rsum_cons, rsum_nil, Rat.one_mul, Rat.add_zero]
    · rw [if_neg h, ind_false h, rsum_nil, Rat.zero_mul]
  · exact rsum_congr fun r _ => rsum_map _ _ _

mutual
/-- The share of a walk for the part of its first run. -/
def shareOwn (o : Nat → Rat) : List Leg → Rat
  | [] => 1
  | r :: w => r.ownNorm⁻¹ * shareOther o w
/-- The share of a walk for the other part. -/
def shareOther (o : Nat → Rat) : List Leg → Rat
  | [] => 1
  | r :: w => wgt o (edgesOf r.arcs) * r.gapNorm⁻¹ * shareOwn o w
end

end Plan

namespace Grid
variable (𝓖 : Grid)

/-- The hold behind the arcs `l` of a run, if it is `h` without a sideways arc. -/
def held (h : Nat) (l : List Arc) : Nat := if 𝓖.flats l = 0 then h else 2

/-- The norm between the arcs `i - 1` and `i` of a run. -/
def midAt (N : Nat → Nat → Nat → Nat → Rat) (h : Nat) (l : List Arc) (i : Nat) : Rat :=
  match l[i]? with
  | some b => N b.tail (𝓖.held h (l.take i)) b.tail (𝓖.front' b)
  | none => 1

/-- The norms between the arcs of a run, from the arc `i` on, for `k` more arcs. -/
def mids (N : Nat → Nat → Nat → Nat → Rat) (h : Nat) (l : List Arc) : Nat → Nat → Rat
  | _, 0 => 1
  | i, k + 1 => 𝓖.midAt N h l i * mids N h l (i + 1) k

/-- The door is at one of the two ends of an arc between `u` and `v`. -/
def At (t : Door) (u v : Nat) : Prop := t.place = u ∧ t.ahead = v ∨ t.place = v ∧ t.ahead = u

instance (t : Door) (u v : Nat) : Decidable (At t u v) := inferInstanceAs (Decidable (_ ∨ _))

/-- What the norms have to satisfy.  `N x h u v` is the norm of a gap from the place `x` with the hold `h` to an arc between `u` and
`v`, and `sib t` are the doors that differ from `t` only by the arc that leaves them. -/
structure Normed (𝓖 : Grid) (D : Plan) (o : Nat → Rat) (N : Nat → Nat → Nat → Nat → Rat) (sib : Nat → List Nat) : Prop where
  odds : ∀ i, 0 ≤ o i
  pos : ∀ x h u v, 0 < N x h u v
  /-- The norm knows no order of the two ends. -/
  swap : ∀ x h u v, N x h u v = N x h v u
  /-- The empty gap and all runs. -/
  sum : ∀ t u v, (if u = (D t).place ∨ v = (D t).place then 1 else 0) + rsum (sib t) (fun s => rsum (D s).runs fun r =>
    if At (D r.next) u v then wgt o (edgesOf r.arcs) else 0) ≤ N (D t).place (D t).hold u v
  one : ∀ x h v, 1 ≤ N x h x v
  same : ∀ t, ∀ s ∈ sib t, (D s).place = (D t).place ∧ (D s).hold = (D t).hold
  last : ∀ t, (D t).place = 𝓖.far → (sib t).length ≤ 1
  gap : ∀ s, ∀ r ∈ (D s).runs, N (D s).place (D s).hold (D r.next).place (D r.next).ahead ≤ r.gapNorm
  own : ∀ s, ∀ r ∈ (D s).runs, 𝓖.mids N ((D s).hold - 1) r.arcs 1 (r.arcs.length - 1) ≤ r.ownNorm
  hold : ∀ s, ∀ r ∈ (D s).runs, (D r.next).hold = 𝓖.held ((D s).hold - 1) r.arcs
  /-- The doors behind the runs with the same arcs are different, and they are siblings. -/
  apart : ∀ s l, (((D s).runs.filter fun r => decide (r.arcs = l)).map Leg.next).Nodup
  sibs : ∀ s, ∀ r ∈ (D s).runs, ∀ r' ∈ (D s).runs, r'.arcs = r.arcs → r'.next ∈ sib r.next

end Grid

namespace Grid
variable {𝓖 : Grid} {D : Plan} {o : Nat → Rat} {N : Nat → Nat → Nat → Nat → Rat} {sib : Nat → List Nat}

/-- Two paths from the same place with the same edges are equal. -/
theorem Ok.path_unique (ok : 𝓖.Ok) {l m : List Arc} {x z z' : Nat} (p : 𝓖.Path x l z) (q : 𝓖.Path x m z')
    (e : edgesOf l = edgesOf m) : l = m := by
  induction l generalizing x m with
  | nil => cases m with | nil => rfl | cons b m => simp at e
  | cons a l ih =>
    cases m with
    | nil => simp at e
    | cons b m =>
      simp only [List.map_cons, List.cons.injEq] at e
      have h : b = a := by
        rcases ok.sound.same a p.1 b q.1 e.1 with h | h
        · exact h
        · -- the turned arc has another tail
          have t : a.tail = a.head := by
            have := q.2.1.trans p.2.1.symm
            rw [h] at this; exact this.symm
          rw [h]
          obtain ⟨i, t', h'⟩ := a
          simp only at t; subst t; rfl
      subst h
      rw [ih p.2.2 q.2.2 e.2]

variable (𝓖 D) in
/-- The door is one where a part with the edges `es` may go on. -/
def Meets (t : Nat) : List Nat → Prop
  | [] => (D t).place = 𝓖.far
  | i :: _ => ∃ b ∈ 𝓖.arcs, b.edge = i ∧ b.tail = (D t).place ∧ 𝓖.front' b = (D t).ahead

/-- Two doors where a part may go on are at the same arc. -/
theorem Meets.at (ok : 𝓖.Ok) {t i : Nat} {es : List Nat} (m : 𝓖.Meets D t (i :: es)) {b : Arc} (hb : b ∈ 𝓖.arcs)
    (e : b.edge = i) : At (D t) b.tail (𝓖.front' b) := by
  obtain ⟨c, hc, e', t, a⟩ := m
  rcases ok.sound.same b hb c hc (e.trans e'.symm) with h | h
  · subst h; exact Or.inl ⟨t.symm, a.symm⟩
  · have r := ok.turn hb (h ▸ hc)
    have r' : 𝓖.rises c = false := by rw [h, rises_turn]; exact r
    refine Or.inr ⟨?_, ?_⟩
    · rw [← t, h, front', r]; rfl
    · rw [← a, front', r', h]; rfl

/-! ## Sums of shares -/

theorem ind_and (A B : Prop) : ind (A ∧ B) = ind A * ind B := by
  by_cases a : A <;> by_cases b : B <;> simp [ind, a, b]

variable (𝓖 D o) in
/-- The shares of the walks for which the part of the first run, or the other one, has the edges `es`. -/
noncomputable def sumOwn (n s : Nat) (es : List Nat) : Rat :=
  rsum (D.walks 𝓖.far n s) fun w => Plan.shareOwn o w * ind (edgesOf (Plan.own w) = es)
variable (𝓖 D o) in
@[inherit_doc sumOwn] noncomputable def sumOther (n s : Nat) (es : List Nat) : Rat :=
  rsum (D.walks 𝓖.far n s) fun w => Plan.shareOther o w * ind (edgesOf (Plan.other w) = es)

theorem sumOther_succ (n s : Nat) (es : List Nat) : 𝓖.sumOther D o (n + 1) s es = ind ((D s).place = 𝓖.far ∧ es = []) +
    rsum (D s).runs fun r => wgt o (edgesOf r.arcs) * r.gapNorm⁻¹ * 𝓖.sumOwn D o n r.next es := by
  rw [sumOther, Plan.rsum_walks]
  congr 1
  · rw [Plan.shareOther, Rat.one_mul, ← ind_and]
    congr 1
    exact propext ⟨fun h => ⟨h.1, h.2.symm⟩, fun h => ⟨h.1, h.2.symm⟩⟩
  · refine rsum_congr fun r _ => ?_
    rw [sumOwn, ← rsum_mul]
    exact rsum_congr fun w _ => by rw [Plan.shareOther, Plan.other, Rat.mul_assoc]

theorem sumOwn_succ (n s : Nat) (es : List Nat) : 𝓖.sumOwn D o (n + 1) s es = ind ((D s).place = 𝓖.far ∧ es = []) +
    rsum (D s).runs fun r => ind (edgesOf r.arcs = es.take r.arcs.length) *
      (r.ownNorm⁻¹ * 𝓖.sumOther D o n r.next (es.drop r.arcs.length)) := by
  rw [sumOwn, Plan.rsum_walks]
  congr 1
  · rw [Plan.shareOwn, Rat.one_mul, ← ind_and]
    congr 1
    exact propext ⟨fun h => ⟨h.1, h.2.symm⟩, fun h => ⟨h.1, h.2.symm⟩⟩
  · refine rsum_congr fun r _ => ?_
    rw [sumOther, ← rsum_mul, ← rsum_mul]
    refine rsum_congr fun w _ => ?_
    have split : (edgesOf (Plan.own (r :: w)) = es) =
        (edgesOf r.arcs = es.take r.arcs.length ∧ edgesOf (Plan.other w) = es.drop r.arcs.length) := by
      rw [Plan.own]
      refine propext ⟨fun h => ?_, fun h => ?_⟩
      · rw [← h, edgesOf, edgesOf, List.map_append]; simp
      · show List.map Arc.edge _ = _
        rw [List.map_append]
        exact (congr (congrArg _ h.1) h.2).trans (List.take_append_drop _ _)
    rw [split, ind_and, Plan.shareOwn]
    grind

theorem mids_pos {N : Nat → Nat → Nat → Nat → Rat} (pos : ∀ x h u v, 0 < N x h u v) (h : Nat) (l : List Arc) (i k : Nat) :
    0 < 𝓖.mids N h l i k := by
  induction k generalizing i with
  | zero => exact (by decide : (0 : Rat) < 1)
  | succ k ih =>
    refine Rat.mul_pos ?_ (ih _)
    rw [midAt]; split
    · exact pos _ _ _ _
    · decide

/-- No run leaves the far side. -/
theorem no_runs (ok : 𝓖.Ok) (doors : ∀ s, 𝓖.DoorOk D (D s)) {s : Nat} (f : (D s).place = 𝓖.far) : (D s).runs = [] := by
  refine List.eq_nil_iff_forall_not_mem.2 fun r hr => ?_
  have h := (doors s).runs r hr
  have := (ok.path_ends h.path).2 f
  exact h.some this.1

theorem path_end {l : List Arc} {x y z : Nat} (p : 𝓖.Path x l y) (q : 𝓖.Path x l z) : y = z := by
  induction l generalizing x with
  | nil => exact p.symm.trans q
  | cons a l ih => exact ih p.2.2 q.2.2

theorem inv_le {a b : Rat} (ha : 0 < a) (h : a ≤ b) : b⁻¹ ≤ a⁻¹ := by
  have hb : 0 < b := Std.lt_of_lt_of_le ha h
  have := Rat.mul_le_mul_of_nonneg_left h (Rat.le_of_lt (Rat.mul_pos (Rat.inv_pos.2 ha) (Rat.inv_pos.2 hb)))
  have e1 : a⁻¹ * b⁻¹ * a = b⁻¹ := by rw [Rat.mul_comm a⁻¹, Rat.mul_assoc, Rat.inv_mul_cancel _ (Rat.ne_of_gt ha), Rat.mul_one]
  have e2 : a⁻¹ * b⁻¹ * b = a⁻¹ := by rw [Rat.mul_assoc, Rat.inv_mul_cancel _ (Rat.ne_of_gt hb), Rat.mul_one]
  rwa [e1, e2] at this

section
variable (ok : 𝓖.Ok) (doors : ∀ s, 𝓖.DoorOk D (D s)) (𝓝 : 𝓖.Normed D o N sib)
include ok doors 𝓝

omit ok doors in
theorem sumOther_nonneg (n s : Nat) (es : List Nat) : 0 ≤ 𝓖.sumOther D o n s es ∧ 0 ≤ 𝓖.sumOwn D o n s es := by
  have norm (s : Nat) (r : Leg) (hr : r ∈ (D s).runs) : 0 ≤ r.gapNorm⁻¹ :=
    Rat.le_of_lt (Rat.inv_pos.2 (Std.lt_of_lt_of_le (𝓝.pos _ _ _ _) (𝓝.gap s r hr)))
  have own (s : Nat) (r : Leg) (hr : r ∈ (D s).runs) : 0 ≤ r.ownNorm⁻¹ := by
    exact Rat.le_of_lt (Rat.inv_pos.2 (Std.lt_of_lt_of_le (mids_pos 𝓝.pos _ _ _ _) (𝓝.own s r hr)))
  induction n generalizing s es with
  | zero =>
    simp only [sumOther, sumOwn, Plan.walks]
    split <;> simp [Plan.shareOther, Plan.shareOwn, Rat.one_mul, Rat.add_zero, ind_nonneg]
  | succ n ih =>
    have stop := ind_nonneg ((D s).place = 𝓖.far ∧ es = [])
    refine ⟨?_, ?_⟩
    · rw [sumOther_succ]
      exact Rat.add_nonneg stop (rsum_nonneg fun r hr =>
        Rat.mul_nonneg (Rat.mul_nonneg (wgt_nonneg 𝓝.odds _) (norm s r hr)) (ih _ _).2)
    · rw [sumOwn_succ]
      exact Rat.add_nonneg stop (rsum_nonneg fun r hr =>
        Rat.mul_nonneg (ind_nonneg _) (Rat.mul_nonneg (own s r hr) (ih _ _).1))

/-- **The gaps behind a door and its siblings**, if the parts behind them are bounded: their shares and the empty gap have the sum 1. -/
theorem others_le {n : Nat} (rest : ∀ t es, 𝓖.sumOwn D o n t es ≤ ind (𝓖.Meets D t es)) (t : Nat) (es : List Nat) :
    rsum (sib t) (fun t' => 𝓖.sumOther D o (n + 1) t' es) ≤ 1 ∧
      ∀ b ∈ 𝓖.arcs, b.tail = (D t).place → es.head? = some b.edge →
        rsum (sib t) (fun t' => 𝓖.sumOther D o (n + 1) t' es) + (N (D t).place (D t).hold b.tail (𝓖.front' b))⁻¹ ≤ 1 := by
  let S (u v : Nat) := rsum (sib t) (fun s => rsum (D s).runs fun r => if At (D r.next) u v then wgt o (edgesOf r.arcs) else 0)
  -- the runs to the same arc have the same norm
  have core (u v : Nat) (at' : ∀ s ∈ sib t, ∀ r ∈ (D s).runs, 𝓖.Meets D r.next es → At (D r.next) u v) :
      rsum (sib t) (fun s => rsum (D s).runs fun r => wgt o (edgesOf r.arcs) * r.gapNorm⁻¹ * 𝓖.sumOwn D o n r.next es)
        ≤ S u v * (N (D t).place (D t).hold u v)⁻¹ := by
    have pos := 𝓝.pos (D t).place (D t).hold u v
    rw [Rat.mul_comm, ← rsum_mul]
    refine rsum_le fun s hs => ?_
    rw [← rsum_mul]
    refine rsum_le fun r hr => ?_
    have w := wgt_nonneg 𝓝.odds (edgesOf r.arcs)
    have g := 𝓝.gap s r hr
    have gp : 0 < r.gapNorm := Std.lt_of_lt_of_le (𝓝.pos _ _ _ _) g
    by_cases m : 𝓖.Meets D r.next es
    · have a := at' s hs r hr m
      rw [if_pos a]
      have e : N (D s).place (D s).hold (D r.next).place (D r.next).ahead = N (D t).place (D t).hold u v := by
        obtain ⟨p, h⟩ := 𝓝.same t s hs
        rw [p, h]
        rcases a with ⟨x, y⟩ | ⟨x, y⟩ <;> rw [x, y]
        exact 𝓝.swap _ _ _ _
      rw [e] at g
      have one : 𝓖.sumOwn D o n r.next es ≤ 1 := Rat.le_trans (rest _ _) (ind_le_one _)
      have inv : r.gapNorm⁻¹ ≤ (N (D t).place (D t).hold u v)⁻¹ := inv_le pos g
      have := Rat.mul_le_mul_of_nonneg_left one (Rat.mul_nonneg w (Rat.le_of_lt (Rat.inv_pos.2 gp)))
      have := Rat.mul_le_mul_of_nonneg_left inv w
      grind
    · have z := rest r.next es
      rw [ind_false m] at z
      have := Rat.mul_le_mul_of_nonneg_left z (Rat.mul_nonneg w (Rat.le_of_lt (Rat.inv_pos.2 gp)))
      refine Rat.le_trans this ?_
      rw [Rat.mul_zero]
      exact Rat.mul_nonneg (Rat.le_of_lt (Rat.inv_pos.2 pos)) (by split; exact w; exact Rat.le_refl)
  have sums : rsum (sib t) (fun t' => 𝓖.sumOther D o (n + 1) t' es) = rsum (sib t) (fun s => ind ((D s).place = 𝓖.far ∧ es = [])) +
      rsum (sib t) (fun s => rsum (D s).runs fun r => wgt o (edgesOf r.arcs) * r.gapNorm⁻¹ * 𝓖.sumOwn D o n r.next es) := by
    rw [← rsum_add]; exact rsum_congr fun s _ => sumOther_succ _ _ _
  have unit (u v : Nat) (c : Rat) (h : c + S u v ≤ N (D t).place (D t).hold u v) :
      S u v * (N (D t).place (D t).hold u v)⁻¹ + c * (N (D t).place (D t).hold u v)⁻¹ ≤ 1 := by
    have pos := 𝓝.pos (D t).place (D t).hold u v
    have := Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt (Rat.inv_pos.2 pos))
    rw [Rat.mul_inv_cancel _ (Rat.ne_of_gt pos)] at this
    grind
  rw [sums]
  cases es with
  | nil =>
    refine ⟨?_, fun _ _ _ h => by simp at h⟩
    by_cases f : (D t).place = 𝓖.far
    · have z : rsum (sib t) (fun s => rsum (D s).runs fun r => wgt o (edgesOf r.arcs) * r.gapNorm⁻¹ * 𝓖.sumOwn D o n r.next []) = 0 := by
        rw [rsum_congr (g := fun _ => 0) fun s hs => by rw [no_runs ok doors ((𝓝.same t s hs).1.trans f), rsum_nil], rsum_zero]
      rw [z, Rat.add_zero]
      refine Rat.le_trans (rsum_le fun s _ => ind_le_one _) ?_
      have := 𝓝.last t f
      generalize sib t = l at this
      rcases l with _ | ⟨a, _ | ⟨b, l⟩⟩
      · exact (by decide : (0 : Rat) ≤ 1)
      · rw [rsum_cons, rsum_nil, Rat.add_zero]; exact Rat.le_refl
      · simp only [List.length_cons] at this; omega
    · have z : rsum (sib t) (fun s => ind ((D s).place = 𝓖.far ∧ ([] : List Nat) = [])) = 0 := by
        rw [rsum_congr (g := fun _ => 0) fun s hs => ind_false fun h => f ((𝓝.same t s hs).1.symm.trans h.1), rsum_zero]
      rw [z, Rat.zero_add]
      have sum := 𝓝.sum t 𝓖.far 𝓖.far
      rw [if_neg (by simpa using fun h => f h.symm)] at sum
      refine Rat.le_trans (core 𝓖.far 𝓖.far fun s _ r _ m => Or.inl ⟨m, ?_⟩) ?_
      · rcases (doors r.next).ahead with ⟨h, _⟩ | ⟨_, h⟩ | ⟨h, _⟩
        · exact absurd (h.symm.trans m) near_ne_far
        · exact h
        · rw [show (D r.next).place = 𝓖.far from m] at h; simp only [far] at h; omega
      · have := unit 𝓖.far 𝓖.far 0 sum
        rwa [Rat.zero_mul, Rat.add_zero] at this
  | cons i es =>
    have z : rsum (sib t) (fun s => ind ((D s).place = 𝓖.far ∧ i :: es = [])) = 0 := by
      rw [rsum_congr (g := fun _ => 0) fun s hs => ind_false fun h => by simp at h, rsum_zero]
    rw [z, Rat.zero_add]
    have first (b : Arc) (hb : b ∈ 𝓖.arcs) (e : b.edge = i) := core b.tail (𝓖.front' b) fun s _ r _ m => Meets.at ok m hb e
    refine ⟨?_, fun b hb tail e => ?_⟩
    · by_cases some : ∃ b ∈ 𝓖.arcs, b.edge = i
      · obtain ⟨b, hb, e⟩ := some
        refine Rat.le_trans (first b hb e) ?_
        have := unit b.tail (𝓖.front' b) 0 (by
          have := 𝓝.sum t b.tail (𝓖.front' b)
          have : (0 : Rat) ≤ if b.tail = (D t).place ∨ 𝓖.front' b = (D t).place then 1 else 0 := by split <;> decide
          grind)
        rwa [Rat.zero_mul, Rat.add_zero] at this
      · refine Rat.le_trans (core 𝓖.far 𝓖.far fun s _ r _ ⟨b, hb, e, _⟩ => absurd ⟨b, hb, e⟩ some) ?_
        have := unit 𝓖.far 𝓖.far 0 (by
          have := 𝓝.sum t 𝓖.far 𝓖.far
          have : (0 : Rat) ≤ if 𝓖.far = (D t).place ∨ 𝓖.far = (D t).place then 1 else 0 := by split <;> decide
          grind)
        rwa [Rat.zero_mul, Rat.add_zero] at this
    · have := first b hb (by simpa using e.symm)
      have sum := 𝓝.sum t b.tail (𝓖.front' b)
      rw [if_pos (Or.inl tail)] at sum
      have := unit _ _ 1 sum
      grind

/-- **The runs of a door**, if the parts behind them are bounded.  A run may stop at a place where another one goes on: then the gap behind
the first and the next arc of the second share the norm between the arcs of the run. -/
theorem own_le {n : Nat} (rest : ∀ t es, rsum (sib t) (fun t' => 𝓖.sumOther D o n t' es) ≤ 1 ∧
      ∀ b ∈ 𝓖.arcs, b.tail = (D t).place → es.head? = some b.edge →
        rsum (sib t) (fun t' => 𝓖.sumOther D o n t' es) + (N (D t).place (D t).hold b.tail (𝓖.front' b))⁻¹ ≤ 1) (s : Nat) (es : List Nat) :
    𝓖.sumOwn D o (n + 1) s es ≤ ind (𝓖.Meets D s es) := by
  rw [sumOwn_succ]
  by_cases f : (D s).place = 𝓖.far
  · rw [no_runs ok doors f, rsum_nil, Rat.add_zero]
    refine ind_mono fun h => ?_
    rw [h.2]; exact h.1
  rw [ind_false fun h => f h.1, Rat.zero_add]
  let M (r : Leg) := edgesOf r.arcs = es.take r.arcs.length
  let O (r : Leg) := 𝓖.sumOther D o n r.next (es.drop r.arcs.length)
  let m (r : Leg) (i : Nat) := 𝓖.mids N ((D s).hold - 1) r.arcs i (r.arcs.length - i)
  let T (i : Nat) := rsum (D s).runs fun r => ind (M r ∧ i ≤ r.arcs.length) * ((m r i)⁻¹ * O r)
  have nonneg (r : Leg) : 0 ≤ O r := (sumOther_nonneg 𝓝 _ _ _).1
  -- two such runs have the same first arcs
  have prefix' (r r' : Leg) (hr : r ∈ (D s).runs) (hr' : r' ∈ (D s).runs) (h : M r) (h' : M r') (i : Nat) (l : i ≤ r.arcs.length)
      (l' : i ≤ r'.arcs.length) : r.arcs.take i = r'.arcs.take i := by
    have p := ((doors s).runs r hr).path
    have p' := ((doors s).runs r' hr').path
    rw [← List.take_append_drop i r.arcs] at p
    rw [← List.take_append_drop i r'.arcs] at p'
    obtain ⟨y, p, _⟩ := Ok.path_append.1 p
    obtain ⟨y', p', _⟩ := Ok.path_append.1 p'
    refine ok.path_unique p p' ?_
    have e : edgesOf (r.arcs.take i) = es.take i := by
      rw [edgesOf, List.map_take, show r.arcs.map Arc.edge = _ from h, List.take_take, Nat.min_eq_left l]
    have e' : edgesOf (r'.arcs.take i) = es.take i := by
      rw [edgesOf, List.map_take, show r'.arcs.map Arc.edge = _ from h', List.take_take, Nat.min_eq_left l']
    rw [e, e']
  have short (r : Leg) (h : M r) : r.arcs.length ≤ es.length := by
    have := congrArg List.length h
    simp only [List.length_map, List.length_take] at this; omega
  have bound (k i : Nat) (hi : 0 < i) (e : i + k = es.length + 1) : T i ≤ 1 := by
    induction k generalizing i with
    | zero =>
      have : T i = 0 := by
        refine (rsum_congr (g := fun _ => 0) fun r _ => ?_).trans (rsum_zero _)
        rw [ind_false fun h => by have := short r h.1; omega, Rat.zero_mul]
      rw [this]; decide
    | succ k ih =>
      have next := ih (i + 1) (by omega) (by omega)
      -- the runs that stop here, and those that go on
      let A := rsum (D s).runs fun r => ind (M r ∧ r.arcs.length = i) * O r
      let G := rsum (D s).runs fun r => ind (M r ∧ i + 1 ≤ r.arcs.length) * ((𝓖.midAt N ((D s).hold - 1) r.arcs i)⁻¹ * ((m r (i + 1))⁻¹ * O r))
      have split : T i = A + G := by
        simp only [T, A, G]
        rw [← rsum_add]
        refine rsum_congr fun r _ => ?_
        by_cases h : M r
        · rcases Nat.lt_trichotomy r.arcs.length i with l | l | l
          · rw [ind_false (by omega), ind_false (by omega), ind_false (by omega)]; grind
          · rw [ind_true ⟨h, by omega⟩, ind_true ⟨h, l⟩, ind_false (by omega)]
            have : m r i = 1 := by simp only [m]; rw [l, Nat.sub_self]; rfl
            rw [this]; grind
          · rw [ind_true ⟨h, by omega⟩, ind_false (by omega), ind_true ⟨h, by omega⟩]
            have : m r i = 𝓖.midAt N ((D s).hold - 1) r.arcs i * m r (i + 1) := by
              simp only [m]
              rw [show r.arcs.length - i = (r.arcs.length - (i + 1)) + 1 by omega]; rfl
            rw [this, Rat.inv_mul_rev]; grind
        · rw [ind_false fun x => h x.1, ind_false fun x => h x.1, ind_false fun x => h x.1]; grind
      -- those that go on
      have go (c : Rat) (hc : 0 ≤ c) (h : ∀ r ∈ (D s).runs, M r → i + 1 ≤ r.arcs.length → (𝓖.midAt N ((D s).hold - 1) r.arcs i)⁻¹ ≤ c) :
          G ≤ c := by
        have : G ≤ c * T (i + 1) := by
          rw [← rsum_mul]
          refine rsum_le fun r hr => ?_
          by_cases x : M r ∧ i + 1 ≤ r.arcs.length
          · rw [ind_true x, Rat.one_mul, Rat.one_mul]
            exact Rat.mul_le_mul_of_nonneg_right (h r hr x.1 x.2)
              (Rat.mul_nonneg (Rat.le_of_lt (Rat.inv_pos.2 (mids_pos 𝓝.pos _ _ _ _))) (nonneg r))
          · rw [ind_false x]; simp [Rat.zero_mul, Rat.mul_zero]
        have := Rat.mul_le_mul_of_nonneg_left next hc
        grind
      rw [split]
      by_cases a : ∃ r ∈ (D s).runs, M r ∧ r.arcs.length = i
      · obtain ⟨r₁, hr₁, h₁, l₁⟩ := a
        obtain ⟨all, more⟩ := rest r₁.next (es.drop i)
        have stop : A ≤ rsum (sib r₁.next) fun t => 𝓖.sumOther D o n t (es.drop i) := by
          refine Rat.le_trans (b := rsum ((D s).runs.filter fun r => decide (r.arcs = r₁.arcs)) fun r =>
            𝓖.sumOther D o n r.next (es.drop i)) ?_ ?_
          · rw [rsum_filter]
            refine rsum_le fun r hr => ?_
            by_cases x : M r ∧ r.arcs.length = i
            · have := prefix' r r₁ hr hr₁ x.1 h₁ i (by omega) (by omega)
              rw [List.take_of_length_le (by omega), List.take_of_length_le (by omega)] at this
              rw [ind_true x, Rat.one_mul, if_pos (by simpa using this)]
              simp only [O]; rw [x.2]; exact Rat.le_refl
            · rw [ind_false x, Rat.zero_mul]
              split
              · exact (sumOther_nonneg 𝓝 _ _ _).1
              · exact Rat.le_refl
          · refine rsum_image Leg.next (f := fun t => 𝓖.sumOther D o n t (es.drop i)) (fun t => (sumOther_nonneg 𝓝 _ _ _).1)
              (𝓝.apart s r₁.arcs) fun r hr => Or.inr ?_
            obtain ⟨hr, e⟩ := List.mem_filter.1 hr
            exact 𝓝.sibs s r₁ hr₁ r hr (by simpa using e)
        by_cases b : ∃ r ∈ (D s).runs, M r ∧ i + 1 ≤ r.arcs.length
        · obtain ⟨r₂, hr₂, h₂, l₂⟩ := b
          have path := ((doors s).runs r₂ hr₂).path
          have at₂ : r₂.arcs = r₂.arcs.take i ++ r₂.arcs[i] :: r₂.arcs.drop (i + 1) :=
            (List.take_append_drop i r₂.arcs).symm.trans (congrArg (r₂.arcs.take i ++ ·) (List.drop_eq_getElem_cons (by omega)))
          have to₁ : r₂.arcs.take i = r₁.arcs := by
            rw [prefix' r₂ r₁ hr₂ hr₁ h₂ h₁ i (by omega) (by omega), List.take_of_length_le (by omega)]
          rw [at₂, to₁] at path
          obtain ⟨y, p, q⟩ := Ok.path_append.1 path
          have tail : r₂.arcs[i].tail = (D r₁.next).place := q.2.1.trans (path_end p ((doors s).runs r₁ hr₁).path)
          have edge : r₂.arcs[i].edge = es[i]'(by have := short r₂ h₂; omega) := by
            have := congrArg (·[i]?) h₂
            simpa [List.getElem?_eq_getElem, l₂, show i < r₂.arcs.length by omega, short r₂ h₂,
              show i < es.length by have := short r₂ h₂; omega] using this
          have := more _ q.1 tail (by rw [List.head?_drop, edge, List.getElem?_eq_getElem])
          refine Rat.le_trans ?_ this
          have := go _ (Rat.le_of_lt (Rat.inv_pos.2 (𝓝.pos (D r₁.next).place (D r₁.next).hold r₂.arcs[i].tail
            (𝓖.front' r₂.arcs[i])))) fun r hr h l => ?_
          · grind
          have same := prefix' r r₂ hr hr₂ h h₂ (i + 1) l l₂
          have item : r.arcs[i]? = some r₂.arcs[i] := by
            have := congrArg (·[i]?) same
            simpa [List.getElem?_take, show i < r₂.arcs.length by omega] using this
          have before : r.arcs.take i = r₁.arcs := by
            rw [prefix' r r₁ hr hr₁ h h₁ i (by omega) (by omega), List.take_of_length_le (by omega)]
          rw [midAt, item]
          simp only
          rw [before, ← 𝓝.hold s r₁ hr₁, tail]
          exact Rat.le_refl
        · have : G ≤ 0 := go 0 Rat.le_refl fun r hr h l => absurd ⟨r, hr, h, l⟩ b
          grind
      · have : A = 0 := by
          refine (rsum_congr (g := fun _ => 0) fun r hr => ?_).trans (rsum_zero _)
          rw [ind_false fun x => a ⟨r, hr, x⟩, Rat.zero_mul]
        rw [this, Rat.zero_add]
        refine go 1 (by decide) fun r _ _ l => ?_
        rw [midAt, List.getElem?_eq_getElem (by omega)]
        have := inv_le (by decide) (𝓝.one r.arcs[i].tail (𝓖.held ((D s).hold - 1) (r.arcs.take i)) (𝓖.front' r.arcs[i]))
        rwa [show (1 : Rat)⁻¹ = 1 by grind] at this
  by_cases some : ∃ r ∈ (D s).runs, M r
  · obtain ⟨r, hr, h⟩ := some
    have meets : 𝓖.Meets D s es := by
      have k := (doors s).runs r hr
      have p := k.path; have q := k.some; have a := k.ahead
      simp only [M] at h
      cases e : r.arcs with
      | nil => exact absurd e q
      | cons b l =>
        rw [e] at p h a
        cases es with
        | nil => simp at h
        | cons i es =>
          simp only [List.map_cons, List.length_cons, List.take_succ_cons, List.cons.injEq] at h
          exact ⟨b, p.1, h.1, p.2.1, (a b rfl).symm⟩
    rw [ind_true meets]
    refine Rat.le_trans (rsum_le fun r hr => ?_) (bound es.length 1 (by decide) (Nat.add_comm _ _))
    by_cases x : M r
    · have some : 1 ≤ r.arcs.length := List.length_pos_iff.2 ((doors s).runs r hr).some
      rw [ind_true x, ind_true ⟨x, some⟩, Rat.one_mul, Rat.one_mul]
      exact Rat.mul_le_mul_of_nonneg_right (inv_le (mids_pos 𝓝.pos _ _ _ _) (𝓝.own s r hr)) (nonneg r)
    · rw [ind_false x, ind_false fun h => x h.1]; simp [Rat.zero_mul]
  · have : rsum (D s).runs (fun r => ind (edgesOf r.arcs = es.take r.arcs.length) *
        (r.ownNorm⁻¹ * 𝓖.sumOther D o n r.next (es.drop r.arcs.length))) = 0 := by
      refine (rsum_congr (g := fun _ => 0) fun r hr => ?_).trans (rsum_zero _)
      rw [ind_false fun x => some ⟨r, hr, x⟩, Rat.zero_mul]
    rw [this]; exact ind_nonneg _

/-- **The shares of the walks from a door**, for both parts. -/
theorem parts_le (n : Nat) : (∀ s es, 𝓖.sumOwn D o n s es ≤ ind (𝓖.Meets D s es)) ∧
    ∀ t es, rsum (sib t) (fun t' => 𝓖.sumOther D o n t' es) ≤ 1 ∧
      ∀ b ∈ 𝓖.arcs, b.tail = (D t).place → es.head? = some b.edge →
        rsum (sib t) (fun t' => 𝓖.sumOther D o n t' es) + (N (D t).place (D t).hold b.tail (𝓖.front' b))⁻¹ ≤ 1 := by
  induction n with
  | zero =>
    have stop (s : Nat) (es : List Nat) : 𝓖.sumOwn D o 0 s es = ind ((D s).place = 𝓖.far ∧ es = []) ∧
        𝓖.sumOther D o 0 s es = ind ((D s).place = 𝓖.far ∧ es = []) := by
      simp only [sumOwn, sumOther, Plan.walks]
      by_cases f : (D s).place = 𝓖.far
      · rw [if_pos f, rsum_cons, rsum_nil, rsum_cons, rsum_nil, ind_and, ind_true f]
        have : (edgesOf (Plan.own []) = es) = (es = []) := propext ⟨Eq.symm, Eq.symm⟩
        have : (edgesOf (Plan.other []) = es) = (es = []) := propext ⟨Eq.symm, Eq.symm⟩
        simp only [Plan.shareOwn, Plan.shareOther, *]
        constructor <;> grind
      · rw [if_neg f, ind_false fun h => f h.1]; exact ⟨rfl, rfl⟩
    have own (s : Nat) (es : List Nat) : 𝓖.sumOwn D o 0 s es ≤ ind (𝓖.Meets D s es) := by
      rw [(stop s es).1]
      refine ind_mono fun h => ?_
      rw [h.2]; exact h.1
    refine ⟨own, fun t es => ?_⟩
    have more : rsum (sib t) (fun t' => 𝓖.sumOther D o 0 t' es) ≤ rsum (sib t) (fun t' => 𝓖.sumOther D o 1 t' es) := by
      refine rsum_le fun t' _ => ?_
      rw [(stop t' es).2, sumOther_succ]
      have : 0 ≤ rsum (D t').runs fun r => wgt o (edgesOf r.arcs) * r.gapNorm⁻¹ * 𝓖.sumOwn D o 0 r.next es :=
        rsum_nonneg fun r hr => Rat.mul_nonneg (Rat.mul_nonneg (wgt_nonneg 𝓝.odds _)
          (Rat.le_of_lt (Rat.inv_pos.2 (Std.lt_of_lt_of_le (𝓝.pos _ _ _ _) (𝓝.gap t' r hr))))) (sumOther_nonneg 𝓝 _ _ _).2
      grind
    obtain ⟨all, next⟩ := others_le ok doors 𝓝 own t es
    exact ⟨Rat.le_trans more all, fun b hb tail e => by have := next b hb tail e; grind⟩
  | succ n ih => exact ⟨own_le ok doors 𝓝 ih.2, others_le ok doors 𝓝 ih.1⟩

/-- **Each reading once.**  The shares of the walks from the near side, of both kinds, add up to at most 1. -/
theorem once {s : Nat} (near : (D s).place = 𝓖.near) (self : s ∈ sib s) (n : Nat) (es : List Nat) :
    𝓖.sumOwn D o (n + 1) s es + 𝓖.sumOther D o (n + 1) s es ≤ 1 := by
  have first := (parts_le ok doors 𝓝 (n + 1)).1 s es
  by_cases m : 𝓖.Meets D s es
  · -- the first arc leaves the near side, so the first run takes it
    have none : 𝓖.sumOther D o (n + 1) s es = 0 := by
      rw [sumOther_succ, ind_false fun h => near_ne_far (near.symm.trans h.1), Rat.zero_add]
      refine (rsum_congr (g := fun _ => 0) fun r hr => ?_).trans (rsum_zero _)
      have k := (doors s).runs r hr
      have away : ¬ 𝓖.Meets D r.next es := fun m' => by
        cases es with
        | nil => exact near_ne_far (near.symm.trans m)
        | cons i es =>
          obtain ⟨b, hb, e, tail, _⟩ := m
          have far' : (D r.next).place ≠ 𝓖.near := fun h => k.some ((ok.path_ends k.path).1 h).1
          rcases Meets.at ok m' hb e with ⟨h, _⟩ | ⟨_, h⟩
          · exact far' (h.trans (tail.trans near))
          · have h := h.trans (tail.trans near)
            rcases (doors r.next).ahead with ⟨x, _⟩ | ⟨_, x⟩ | ⟨_, x, _⟩
            · exact far' x
            · exact near_ne_far (h.symm.trans x)
            · rw [h] at x; simp only [Grid.near] at x; omega
      have z := (parts_le ok doors 𝓝 n).1 r.next es
      rw [ind_false away] at z
      rw [Rat.le_antisymm z (sumOther_nonneg 𝓝 _ _ _).2, Rat.mul_zero]
    rw [none, Rat.add_zero]
    exact Rat.le_trans first (ind_le_one _)
  · rw [ind_false m] at first
    have := le_rsum (f := fun t => 𝓖.sumOther D o (n + 1) t es) (fun t _ => (sumOther_nonneg 𝓝 _ _ _).1) self
    have := ((parts_le ok doors 𝓝 (n + 1)).2 s es).1
    grind

end

end Grid
end LerProof
