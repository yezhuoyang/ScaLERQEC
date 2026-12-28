import LerProof.Once
import LerProof.Fares
/-!
# A lower end from the walks through the doors

Each walk gives two patterns of marks, and a decoder errs on one of them.  The walk counts with the smaller one of its two shares, times
the probability that the quiet edges have no mark, times one minus the price of the rivals.  `Grid.floor_walks` is the sum: it is at most
the probability that the decoder errs.

The smaller one of two products is no product.  A *lane* is the exponent of the ratio of the two products up to now, rounded:
`Plan.lane` is a sum of products that stays below both of them.
-/
namespace LerProof
open DecoderProof

/-! ## Lanes -/

/-- Powers of a number, and the values of the lanes at the far side. -/
structure Lanes where
  pow : Int → Rat
  last : Int → Rat
  reach : Nat

structure Lanes.Ok (Λ : Lanes) : Prop where
  add : ∀ a b, Λ.pow (a + b) = Λ.pow a * Λ.pow b
  pos : ∀ a, 0 < Λ.pow a
  last : ∀ j, 0 ≤ Λ.last j ∧ Λ.last j ≤ Λ.pow j ∧ Λ.last j ≤ Λ.pow (-j)

namespace Plan

/-- The weight of a walk in the lane `j`. -/
def lane (Λ : Lanes) : List Leg → Int → Rat
  | [], j => if j.natAbs ≤ Λ.reach then Λ.last j else 0
  | r :: w, j => if j.natAbs ≤ Λ.reach then r.lo * lane Λ w (-(j + r.shift)) + r.hi * lane Λ w (-(j + r.shift + 1)) else 0

mutual
/-- The two products of a walk: the first run is a gap, or it is its own run. -/
def sideGap : List Leg → Rat
  | [] => 1
  | r :: w => r.rate * r.gapNorm⁻¹ * sideOwn w
@[inherit_doc sideGap] def sideOwn : List Leg → Rat
  | [] => 1
  | r :: w => r.rate * r.ownNorm⁻¹ * sideGap w
end

/-- What the weights of a run have to satisfy. -/
structure Weighed (Λ : Lanes) (r : Leg) : Prop where
  lo : 0 ≤ r.lo
  hi : 0 ≤ r.hi
  gapNorm : 0 < r.gapNorm
  ownNorm : 0 < r.ownNorm
  asGap : (r.lo * Λ.pow r.shift + r.hi * Λ.pow (r.shift + 1)) * r.gapNorm ≤ r.rate
  asOwn : (r.lo * Λ.pow (-r.shift) + r.hi * Λ.pow (-(r.shift + 1))) * r.ownNorm ≤ r.rate

theorem Weighed.rate {Λ : Lanes} {r : Leg} (ok : Λ.Ok) (h : Weighed Λ r) : 0 ≤ r.rate :=
  Rat.le_trans (Rat.mul_nonneg (Rat.add_nonneg (Rat.mul_nonneg h.lo (Rat.le_of_lt (ok.pos _)))
    (Rat.mul_nonneg h.hi (Rat.le_of_lt (ok.pos _)))) (Rat.le_of_lt h.gapNorm)) h.asGap

/-- **A lane is below both products.** -/
theorem lane_le {Λ : Lanes} (ok : Λ.Ok) {w : List Leg} (h : ∀ r ∈ w, Weighed Λ r) (j : Int) :
    0 ≤ lane Λ w j ∧ lane Λ w j ≤ Λ.pow j * sideGap w ∧ lane Λ w j ≤ Λ.pow (-j) * sideOwn w ∧ 0 ≤ sideGap w ∧ 0 ≤ sideOwn w := by
  induction w generalizing j with
  | nil =>
    obtain ⟨a, b, c⟩ := ok.last j
    simp only [lane, sideGap, sideOwn, Rat.mul_one]
    refine ⟨?_, ?_, ?_, by decide, by decide⟩ <;> split <;> first | assumption | exact Rat.le_refl | exact Rat.le_of_lt (ok.pos _)
  | cons r w ih =>
    have q := h r (by simp)
    have ih := ih fun r' h' => h r' (by simp [h'])
    have rate := q.rate ok
    obtain ⟨a1, b1, c1, sg, so⟩ := ih (-(j + r.shift))
    obtain ⟨a2, b2, c2, _⟩ := ih (-(j + r.shift + 1))
    have ig := Rat.le_of_lt (Rat.inv_pos.2 q.gapNorm)
    have io := Rat.le_of_lt (Rat.inv_pos.2 q.ownNorm)
    have pj := ok.pos j
    have pj' := ok.pos (-j)
    have gn : 0 ≤ sideGap (r :: w) := Rat.mul_nonneg (Rat.mul_nonneg rate ig) so
    have on : 0 ≤ sideOwn (r :: w) := Rat.mul_nonneg (Rat.mul_nonneg rate io) sg
    -- the factor of the run, for each of the two products
    have each {x n : Rat} (hn : 0 < n) (hx : x * n ≤ r.rate) : x ≤ r.rate * n⁻¹ := by
      have := Rat.mul_le_mul_of_nonneg_right hx (Rat.le_of_lt (Rat.inv_pos.2 hn))
      rwa [Rat.mul_assoc, Rat.mul_inv_cancel _ (Rat.ne_of_gt hn), Rat.mul_one] at this
    have g := each q.gapNorm q.asGap
    have o := each q.ownNorm q.asOwn
    refine ⟨?_, ?_, ?_, gn, on⟩ <;> rw [lane] <;> split
    · exact Rat.add_nonneg (Rat.mul_nonneg q.lo a1) (Rat.mul_nonneg q.hi a2)
    · exact Rat.le_refl
    · rw [Int.neg_neg] at c1 c2
      have e1 : Λ.pow (j + r.shift) = Λ.pow j * Λ.pow r.shift := ok.add _ _
      have e2 : Λ.pow (j + r.shift + 1) = Λ.pow j * Λ.pow (r.shift + 1) := by rw [Int.add_assoc]; exact ok.add _ _
      have := Rat.mul_le_mul_of_nonneg_left c1 q.lo
      have := Rat.mul_le_mul_of_nonneg_left c2 q.hi
      have := Rat.mul_le_mul_of_nonneg_left g (Rat.mul_nonneg (Rat.le_of_lt pj) so)
      rw [e1] at *; rw [e2] at *
      rw [sideGap]; grind
    · exact Rat.mul_nonneg (Rat.le_of_lt pj) gn
    · have e1 : Λ.pow (-(j + r.shift)) = Λ.pow (-j) * Λ.pow (-r.shift) := by rw [Int.neg_add]; exact ok.add _ _
      have e2 : Λ.pow (-(j + r.shift + 1)) = Λ.pow (-j) * Λ.pow (-(r.shift + 1)) := by rw [Int.add_assoc, Int.neg_add]; exact ok.add _ _
      have := Rat.mul_le_mul_of_nonneg_left b1 q.lo
      have := Rat.mul_le_mul_of_nonneg_left b2 q.hi
      have := Rat.mul_le_mul_of_nonneg_left o (Rat.mul_nonneg (Rat.le_of_lt pj') sg)
      rw [e1] at *; rw [e2] at *
      rw [sideOwn]; grind
    · exact Rat.mul_nonneg (Rat.le_of_lt pj') on

end Plan

/-! ## Quiet edges -/

theorem unit_part {f : Nat → Rat} (h : ∀ i, 0 ≤ f i ∧ f i ≤ 1) (F : List Nat) : 0 ≤ wgt f F ∧ wgt f F ≤ 1 := by
  induction F with
  | nil => exact ⟨(by decide : (0 : Rat) ≤ 1), Rat.le_refl⟩
  | cons i F ih =>
    have a := h i
    refine ⟨Rat.mul_nonneg a.1 ih.1, ?_⟩
    have := Rat.mul_le_mul_of_nonneg_left ih.2 a.1
    rw [wgt]; grind

theorem nodup_eraseDups (l : List Nat) : l.eraseDups.Nodup := by
  suffices ∀ n, ∀ l : List Nat, l.length ≤ n → l.eraseDups.Nodup from this _ l (Nat.le_refl _)
  intro n
  induction n with
  | zero => intro l h; rw [List.length_eq_zero_iff.1 (Nat.le_zero.1 h)]; exact List.nodup_nil
  | succ n ih =>
    intro l h
    cases l with
    | nil => exact List.nodup_nil
    | cons a l =>
      rw [List.eraseDups_cons, List.nodup_cons]
      refine ⟨fun m => by simpa using List.mem_eraseDups.1 m, ih _ ?_⟩
      have := List.length_filter_le (fun b => !b == a) l
      simp only [List.length_cons] at h; omega

theorem wgt_perm {f : Nat → Rat} {F G : List Nat} (p : F.Perm G) : wgt f F = wgt f G := by
  induction p with
  | nil => rfl
  | cons a _ ih => rw [wgt, wgt, ih]
  | swap a b _ => simp only [wgt]; grind
  | trans _ _ h h' => exact h.trans h'

/-- To keep fewer edges quiet is more likely. -/
theorem wgt_sub {f : Nat → Rat} (h : ∀ i, 0 ≤ f i ∧ f i ≤ 1) {N F : List Nat} (nodup : N.Nodup) (sub : ∀ i ∈ N, i ∈ F) :
    wgt f F ≤ wgt f N := by
  induction F generalizing N with
  | nil => rw [show N = [] from List.eq_nil_iff_forall_not_mem.2 fun i hi => by simpa using sub i hi]; exact Rat.le_refl
  | cons j F ih =>
    have hj := h j
    by_cases c : j ∈ N
    · have p := List.perm_cons_erase c
      have := ih (N := N.erase j) (nodup.erase j) fun i hi => by
        have := (nodup.mem_erase_iff.1 hi)
        exact (List.mem_cons.1 (sub i this.2)).resolve_left this.1
      have e : wgt f N = f j * wgt f (N.erase j) := wgt_perm p
      rw [e, wgt]
      exact Rat.mul_le_mul_of_nonneg_left this hj.1
    · have := ih nodup fun i hi => (List.mem_cons.1 (sub i hi)).resolve_left fun e => c (e ▸ hi)
      have u := unit_part h F
      have := Rat.mul_le_mul_of_nonneg_right hj.2 u.1
      rw [wgt]; grind

/-! ## The sum -/

namespace Plan

theorem edgesOf_append (l m : List Arc) : edgesOf (l ++ m) = edgesOf l ++ edgesOf m := List.map_append

theorem shares_nonneg {o : Nat → Rat} (odds : ∀ i, 0 ≤ o i) {w : List Leg} (norms : ∀ r ∈ w, 0 < r.gapNorm ∧ 0 < r.ownNorm) :
    0 ≤ shareOwn o w ∧ 0 ≤ shareOther o w := by
  induction w with
  | nil => exact ⟨(by decide : (0 : Rat) ≤ 1), (by decide : (0 : Rat) ≤ 1)⟩
  | cons r w ih =>
    obtain ⟨a, b⟩ := ih fun r' h => norms r' (by simp [h])
    obtain ⟨g, n⟩ := norms r (by simp)
    exact ⟨Rat.mul_nonneg (Rat.le_of_lt (Rat.inv_pos.2 n)) b,
      Rat.mul_nonneg (Rat.mul_nonneg (wgt_nonneg odds _) (Rat.le_of_lt (Rat.inv_pos.2 g))) a⟩

theorem goes_mem {D : Plan} {Φ : Leg → Prop} (h : ∀ s, ∀ r ∈ (D s).runs, Φ r) {z s : Nat} {w : List Leg} (go : D.Goes z s w) :
    ∀ r ∈ w, Φ r := by
  induction w generalizing s with
  | nil => simp
  | cons r w ih =>
    intro r' hr'
    rcases List.mem_cons.1 hr' with rfl | hr'
    · exact h s _ go.1
    · exact ih go.2 r' hr'

/-- The run's rate is the probability of its own marks and of some quiet edges. -/
structure Calm (𝓖 : Grid) (D : Plan) (π : Nat → Rat) (s : Nat) (r : Leg) (q : List Nat) : Prop where
  quiet : ∀ a ∈ 𝓖.arcs, 𝓖.free (D.gap s r.next) a = false → a.edge ∈ q ∨ a.edge ∈ edgesOf r.arcs
  rate : r.rate ≤ wgt π (edgesOf r.arcs) * wgt (fun i => 1 - π i) q

variable {𝓖 : Grid} {D : Plan} {π o : Nat → Rat}

theorem Quiet.mono {B C : List Nat} (sub : ∀ i ∈ B, i ∈ C) {s : Nat} {w : List Leg} (h : D.Quiet 𝓖 B s w) : D.Quiet 𝓖 C s w := by
  induction w generalizing s with
  | nil => trivial
  | cons r w ih => exact ⟨fun a ha f => sub _ (h.1 a ha f), ih h.2⟩

/-- The two products are at most the shares, times the probability of the marks and of the quiet edges. -/
theorem sides_le (prob : ∀ i, 0 ≤ π i ∧ π i ≤ 1) (odds : ∀ i, 0 ≤ o i ∧ π i ≤ o i * (1 - π i))
    (norms : ∀ s, ∀ r ∈ (D s).runs, 0 ≤ r.rate ∧ 0 < r.gapNorm ∧ 0 < r.ownNorm) (calm : ∀ s, ∀ r ∈ (D s).runs, ∃ q, D.Calm 𝓖 π s r q)
    {s : Nat} {w : List Leg} (go : D.Goes 𝓖.far s w) : ∃ q : List Nat, D.Quiet 𝓖 (q ++ edgesOf (w.flatMap Leg.arcs)) s w ∧
      (0 ≤ sideOwn w ∧ sideOwn w ≤ shareOwn o w * Swap.chance π (edgesOf (own w)) (edgesOf (other w)) * wgt (fun i => 1 - π i) q) ∧
      0 ≤ sideGap w ∧ sideGap w ≤ shareOther o w * Swap.chance π (edgesOf (other w)) (edgesOf (own w)) * wgt (fun i => 1 - π i) q := by
  have anti (i : Nat) : 0 ≤ 1 - π i := by have := prob i; grind
  induction w generalizing s with
  | nil =>
    refine ⟨[], trivial, ?_⟩
    simp only [sideOwn, sideGap, shareOwn, shareOther, own, other, List.map_nil, Swap.chance, wgt, Rat.one_mul]
    exact ⟨⟨(by decide : (0 : Rat) ≤ 1), Rat.le_refl⟩, (by decide : (0 : Rat) ≤ 1), Rat.le_refl⟩
  | cons r w ih =>
    obtain ⟨q₁, quiet₁, ⟨so, ho⟩, sg, hg⟩ := ih go.2
    obtain ⟨q₀, quiet₀, rate⟩ := calm s r go.1
    obtain ⟨r0, gn, on⟩ := norms s r go.1
    have part (n A S x : Rat) (hn : 0 < n) (h : r.rate ≤ A * wgt (fun i => 1 - π i) q₀) (hx : 0 ≤ x)
        (le : x ≤ S * wgt (fun i => 1 - π i) q₁) :
        0 ≤ r.rate * n⁻¹ * x ∧ r.rate * n⁻¹ * x ≤ n⁻¹ * A * S * wgt (fun i => 1 - π i) (q₀ ++ q₁) := by
      have hn := Rat.le_of_lt (Rat.inv_pos.2 hn)
      refine ⟨Rat.mul_nonneg (Rat.mul_nonneg r0 hn) hx, ?_⟩
      have a := Rat.mul_le_mul_of_nonneg_left le (Rat.mul_nonneg r0 hn)
      have b := Rat.mul_le_mul_of_nonneg_right h (Rat.mul_nonneg hn (Rat.le_trans hx le))
      rw [wgt_append]; grind
    refine ⟨q₀ ++ q₁, ⟨fun a ha f => ?_, quiet₁.mono fun i hi => ?_⟩, ?_, ?_⟩
    · rcases quiet₀ a ha f with h | h
      · simp [h]
      · refine List.mem_append_right _ ?_
        rw [List.flatMap_cons, edgesOf_append]; exact List.mem_append_left _ h
    · rw [List.flatMap_cons, edgesOf_append]
      rcases List.mem_append.1 hi with h | h
      · simp [h]
      · exact List.mem_append_right _ (List.mem_append_right _ h)
    · have := part r.ownNorm _ _ _ on rate sg hg
      refine ⟨this.1, Rat.le_trans this.2 ?_⟩
      rw [shareOwn, own, other, edgesOf_append, Swap.chance, Swap.chance, wgt_append π]
      grind
    · have more : wgt π (edgesOf r.arcs) ≤ wgt o (edgesOf r.arcs) * wgt (fun i => 1 - π i) (edgesOf r.arcs) := by
        generalize edgesOf r.arcs = F
        induction F with
        | nil => simp only [wgt, Rat.mul_one]; exact Rat.le_refl
        | cons i F ih =>
          have a := Rat.mul_le_mul_of_nonneg_right (odds i).2 (wgt_nonneg (fun i => (prob i).1) F)
          have b := Rat.mul_le_mul_of_nonneg_left ih (Rat.mul_nonneg (odds i).1 (anti i))
          simp only [wgt]; grind
      have := part r.gapNorm _ _ _ gn (Rat.le_trans rate (Rat.mul_le_mul_of_nonneg_right more (wgt_nonneg anti q₀))) so ho
      refine ⟨this.1, Rat.le_trans this.2 ?_⟩
      rw [shareOther, own, other, edgesOf_append, Swap.chance, Swap.chance, wgt_append _ (edgesOf r.arcs)]
      grind

end Plan

namespace Grid
variable {𝓖 : Grid} {D : Plan} {σ : Type}

/-- The empty gap at the near side. -/
def side (𝓖 : Grid) : Gap := ⟨𝓖.near, 𝓖.near, 𝓖.near, 𝓖.near⟩

/-- What the rivals of both parts of a walk cost. -/
def toll (𝓖 : Grid) (D : Plan) (𝓜 : Meter σ) (s : Nat) (w : List Leg) : Rat :=
  𝓜.total 𝓖.side (D.along 𝓖 s w) + 𝓜.total (D.between 𝓖 s w).1 (D.between 𝓖 s w).2

/-- What the numbers of the walks have to satisfy. -/
structure Weights (𝓖 : Grid) (D : Plan) (π o : Nat → Rat) (Λ : Lanes) : Prop where
  lanes : Λ.Ok
  prob : ∀ i, 0 ≤ π i ∧ π i ≤ 1
  odds : ∀ i, 0 ≤ o i ∧ π i ≤ o i * (1 - π i)
  runs : ∀ s, ∀ r ∈ (D s).runs, Plan.Weighed Λ r ∧ ∃ q, D.Calm 𝓖 π s r q

variable {E : (Choice → Rat) → Rat} {π o : Nat → Rat} {Λ : Lanes} {𝓟 : Fares}

/-- **What one walk gives.** -/
theorem Weights.walk (𝓦 : 𝓖.Weights D π o Λ) (law : Product E π) (ok : 𝓟.Ok 𝓖 π) (doors : ∀ s, 𝓖.DoorOk D (D s)) {s : Nat}
    (near : (D s).place = 𝓖.near) {w : List Leg} (go : D.Goes 𝓖.far s w) :
    Plan.lane Λ w 0 * (1 - 𝓖.toll D (𝓟.meter 𝓖 π) s w)
      ≤ min (Plan.shareOwn o w * Swap.chance π (edgesOf (Plan.own w)) (edgesOf (Plan.other w)))
          (Plan.shareOther o w * Swap.chance π (edgesOf (Plan.other w)) (edgesOf (Plan.own w)))
        * E fun y => ind (𝓖.rule.Both ⟨Plan.own w, Plan.other w, 0, 0⟩ y) := by
  have sound := ok.grid.sound
  have weighed (s : Nat) (r : Leg) (hr : r ∈ (D s).runs) := (𝓦.runs s r hr).1
  obtain ⟨q, quiet, ⟨_, own⟩, _, other⟩ := Plan.sides_le 𝓦.prob 𝓦.odds
    (fun s r hr => ⟨(weighed s r hr).rate 𝓦.lanes, (weighed s r hr).gapNorm, (weighed s r hr).ownNorm⟩)
    (fun s r hr => (𝓦.runs s r hr).2) go
  obtain ⟨lane0, laneG, laneO, _⟩ := Plan.lane_le 𝓦.lanes (Plan.goes_mem weighed go) 0
  have one : Λ.pow 0 = 1 := by
    have := 𝓦.lanes.add 0 0
    have := 𝓦.lanes.pos 0
    rw [Int.add_zero] at *
    have : Λ.pow 0 * (Λ.pow 0 - 1) = 0 := by grind
    rcases Rat.mul_eq_zero.1 this with h | h <;> grind
  rw [one, Rat.one_mul] at laneG
  rw [show -(0 : Int) = 0 from rfl, one, Rat.one_mul] at laneO
  -- the quiet edges, without those of the walk
  let W := edgesOf (Plan.own w) ++ edgesOf (Plan.other w)
  let N := q.eraseDups.filter fun i => decide (i ∉ W)
  have nodup : N.Nodup := (nodup_eraseDups q).filter _
  have part (i : Nat) : 0 ≤ 1 - π i ∧ 1 - π i ≤ 1 := by have := 𝓦.prob i; grind
  have more : wgt (fun i => 1 - π i) q ≤ wgt (fun i => 1 - π i) N :=
    wgt_sub part nodup fun i hi => List.mem_eraseDups.1 (List.mem_filter.1 hi).1
  have all : D.Quiet 𝓖 (W ++ N) s w := quiet.mono fun i hi => by
    by_cases c : i ∈ W
    · exact List.mem_append_left _ c
    · rcases List.mem_append.1 hi with h | h
      · exact List.mem_append_right _ (List.mem_filter.2 ⟨List.mem_eraseDups.2 h, decide_eq_true c⟩)
      · refine absurd ?_ c
        have := ((Grid.Ok.parts_perm w).map Arc.edge).mem_iff.2 h
        rwa [List.map_append] at this
  obtain ⟨seqO, seqA, _⟩ := ok.grid.parts_seq doors go
  have side := ok.grid.side_quiet (B := W ++ N) (g := 𝓖.side) (Or.inl rfl) rfl
  have steps := ok.grid.along_steps doors go side near.symm (Or.inl (need_self _)) all
  have fits := ok.grid.along_fits doors go (g₀ := 𝓖.side) near.symm (by
    rcases (doors s).ahead with ⟨_, h⟩ | ⟨h, _⟩ | ⟨h, _⟩
    · exact h.symm
    · exact absurd (near.symm.trans h) near_ne_far
    · rw [near] at h; simp only [Grid.near] at h; omega)
  have steps' := ok.grid.between_steps doors go all
  have fits' := ok.grid.between_fits doors go
  have start : (D.between 𝓖 s w).1.start = 𝓖.near := by rw [← near]; cases w <;> rfl
  have avoid {F A : List Nat} (sub : ∀ i ∈ W ++ N, i ∈ F ∨ i ∈ A ++ N) (G : List Arc) (h : 𝓖.rule.Seq G) (n : G ≠ [])
      (out : ∀ a ∈ G, a.edge ∉ A ++ N ∧ a.edge ∉ F) : 𝓖.Avoids (W ++ N) G :=
    ⟨h, n, fun a ha m => (sub _ m).elim (out a ha).2 (out a ha).1⟩
  have costO := Meter.sound (ok.pays (W ++ N)) fits rfl steps (B := edgesOf (Plan.other w) ++ N) (by
    rw [along_fst]
    exact avoid fun i hi => by simp only [W, List.mem_append] at hi ⊢; grind)
  have costA := Meter.sound (ok.pays (W ++ N)) fits' start steps' (B := edgesOf (Plan.own w) ++ N) (by
    rw [between_fst]
    exact avoid fun i hi => by simp only [W, List.mem_append] at hi ⊢; grind)
  have tightO := Ok.tight fits rfl steps
  have tightA := Ok.tight fits' start steps'
  rw [along_fst] at costO tightO
  rw [between_fst] at costA tightA
  have calm := Rule.calm_cost law sound (w := ⟨Plan.own w, Plan.other w, 0, 0⟩) tightO tightA seqO seqA nodup costO costA
  change wgt (fun i => 1 - π i) N * (1 - 𝓖.toll D (𝓟.meter 𝓖 π) s w) ≤ _ at calm
  generalize 𝓖.toll D (𝓟.meter 𝓖 π) s w = t at *
  obtain ⟨s1, s2⟩ := Plan.shares_nonneg (fun i => (𝓦.odds i).1) fun r hr => by
    have := Plan.goes_mem weighed go r hr; exact ⟨this.gapNorm, this.ownNorm⟩
  have chance (F A : List Nat) : 0 ≤ Swap.chance π F A :=
    Rat.mul_nonneg (wgt_nonneg (fun i => (𝓦.prob i).1) F) (wgt_nonneg (fun i => (part i).1) A)
  have m1 := Rat.mul_nonneg s1 (chance (edgesOf (Plan.own w)) (edgesOf (Plan.other w)))
  have m2 := Rat.mul_nonneg s2 (chance (edgesOf (Plan.other w)) (edgesOf (Plan.own w)))
  have l1 := Rat.le_trans laneO (Rat.le_trans own (Rat.mul_le_mul_of_nonneg_left more m1))
  have l2 := Rat.le_trans laneG (Rat.le_trans other (Rat.mul_le_mul_of_nonneg_left more m2))
  generalize Plan.shareOwn o w * Swap.chance π (edgesOf (Plan.own w)) (edgesOf (Plan.other w)) = a at *
  generalize Plan.shareOther o w * Swap.chance π (edgesOf (Plan.other w)) (edgesOf (Plan.own w)) = b at *
  have least : 0 ≤ min a b ∧ Plan.lane Λ w 0 ≤ min a b * wgt (fun i => 1 - π i) N := by
    rw [show min a b = if a ≤ b then a else b from rfl]
    split
    · exact ⟨m1, l1⟩
    · exact ⟨m2, l2⟩
  by_cases c : t ≤ 1
  · refine Rat.le_trans ?_ (Rat.mul_le_mul_of_nonneg_left calm least.1)
    have := Rat.mul_le_mul_of_nonneg_right least.2 (show 0 ≤ 1 - t by grind)
    grind
  · -- the price is too high for this walk to give anything
    have e : 0 ≤ E fun y => ind (𝓖.rule.Both ⟨Plan.own w, Plan.other w, 0, 0⟩ y) := law.nonneg fun y => ind_nonneg _
    have := Rat.mul_nonneg least.1 e
    have := Rat.mul_nonneg lane0 (show 0 ≤ t - 1 by grind)
    grind

/-- **The lower end from the walks.**  `wrong` is the set of patterns of marks for which a decoder errs, and it errs on one of the
two patterns of each walk. -/
theorem Weights.floor_walks (𝓦 : 𝓖.Weights D π o Λ) (law : Product E π) (ok : 𝓟.Ok 𝓖 π) (doors : ∀ s, 𝓖.DoorOk D (D s))
    {N : Nat → Nat → Nat → Nat → Rat} {sib : Nat → List Nat} (𝓝 : 𝓖.Normed D o N sib) {s : Nat} (near : (D s).place = 𝓖.near)
    (self : s ∈ sib s) {wrong : Choice → Prop}
    (errs : ∀ w, D.Goes 𝓖.far s w → ∀ y, wrong (Swap.fill (edgesOf (Plan.own w)) (edgesOf (Plan.other w)) y) ∨
      wrong (Swap.fill (edgesOf (Plan.other w)) (edgesOf (Plan.own w)) y)) (n : Nat) :
    rsum (D.walks 𝓖.far (n + 1) s) (fun w => Plan.lane Λ w 0 * (1 - 𝓖.toll D (𝓟.meter 𝓖 π) s w)) ≤ E fun y => ind (wrong y) := by
  let m (w : List Leg) := min (Plan.shareOwn o w * Swap.chance π (edgesOf (Plan.own w)) (edgesOf (Plan.other w)))
    (Plan.shareOther o w * Swap.chance π (edgesOf (Plan.other w)) (edgesOf (Plan.own w)))
  let one (w : List Leg) : SplitWay × Rat := (⟨Plan.own w, Plan.other w, Plan.shareOwn o w, Plan.shareOther o w⟩, m w)
  let two (w : List Leg) : SplitWay × Rat := (⟨Plan.other w, Plan.own w, Plan.shareOther o w, Plan.shareOwn o w⟩, m w)
  let W := D.walks 𝓖.far (n + 1) s
  have go {w : List Leg} (h : w ∈ W) : D.Goes 𝓖.far s w := Plan.walks_go h
  have facts {w : List Leg} (h : w ∈ W) : 𝓖.rule.SplitOk π wrong (one w).1 (m w) ∧ 𝓖.rule.SplitOk π wrong (two w).1 (m w) := by
    have g := go h
    obtain ⟨seqO, seqA, nodup⟩ := ok.grid.parts_seq doors g
    obtain ⟨s1, s2⟩ := Plan.shares_nonneg (fun i => (𝓦.odds i).1) fun r hr => by
      have := Plan.goes_mem (fun s r hr => (𝓦.runs s r hr).1) g r hr; exact ⟨this.gapNorm, this.ownNorm⟩
    have chance (F A : List Nat) : 0 ≤ Swap.chance π F A :=
      Rat.mul_nonneg (wgt_nonneg (fun i => (𝓦.prob i).1) F) (wgt_nonneg (fun i => by have := 𝓦.prob i; grind) A)
    have a := Rat.mul_nonneg s1 (chance (edgesOf (Plan.own w)) (edgesOf (Plan.other w)))
    have b := Rat.mul_nonneg s2 (chance (edgesOf (Plan.other w)) (edgesOf (Plan.own w)))
    have least {a b : Rat} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ min a b ∧ min a b ≤ a ∧ min a b ≤ b := by
      rw [show min a b = if a ≤ b then a else b from rfl]
      split <;> refine ⟨?_, ?_, ?_⟩ <;> grind
    obtain ⟨l0, l1, l2⟩ := least a b
    exact ⟨⟨seqO, seqA, nodup, errs w g, s1, s2, l0, l1, l2⟩,
      ⟨seqA, seqO, List.perm_append_comm.nodup_iff.1 nodup, fun y => (errs w g y).symm, s2, s1, l0, l2, l1⟩⟩
  have sums (es : List Nat) := once ok.grid doors 𝓝 near self n es
  have key := Rule.floor_splits (R := 𝓖.rule) law (wrong := wrong) (ws := W.map one ++ W.map two) (fun x hx => by
    rcases List.mem_append.1 hx with h | h <;> obtain ⟨w, hw, rfl⟩ := List.mem_map.1 h
    · exact (facts hw).1
    · exact (facts hw).2) (fun es => by
      rw [rsum_append, rsum_map, rsum_map]; exact sums es) (fun es => by
      rw [rsum_append, rsum_map, rsum_map, Rat.add_comm]; exact sums es)
  rw [rsum_append, rsum_map, rsum_map] at key
  have each {w : List Leg} (h : w ∈ W) := 𝓦.walk law ok doors near (go h)
  have first : rsum W (fun w => Plan.lane Λ w 0 * (1 - 𝓖.toll D (𝓟.meter 𝓖 π) s w)) ≤
      rsum W fun w => (one w).2 * E fun y => ind (𝓖.rule.Both (one w).1 y) := rsum_le fun w hw => each hw
  have second : rsum W (fun w => Plan.lane Λ w 0 * (1 - 𝓖.toll D (𝓟.meter 𝓖 π) s w)) ≤
      rsum W fun w => (two w).2 * E fun y => ind (𝓖.rule.Both (two w).1 y) := rsum_le fun w hw => by
    have e : (fun y => ind (𝓖.rule.Both (two w).1 y)) = fun y => ind (𝓖.rule.Both ⟨Plan.own w, Plan.other w, 0, 0⟩ y) :=
      funext fun y => congrArg ind (propext And.comm)
    rw [e]; exact each hw
  grind

end Grid
end LerProof
