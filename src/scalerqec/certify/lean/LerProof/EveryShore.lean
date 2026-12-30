import LerProof.EveryLand
/-!
# The arcs to the two sides

The errors at a side end arcs that lead there.  `Banks` says what a circuit has to meet: all errors that lead from one check to a side have together at most the probability `n · x`.
`shores` is the program for the arcs from a check to a side, with one row for each level, and `near_spec` and `far_spec` say what its answer `true` means.
-/
namespace LerProof.Memory
open DecoderProof

variable {W : Weights} {d r : Nat}

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

/-! ## The goals -/

variable (d r) in
/-- The errors that lead from the check `Q` to the near side. -/
def toNear (Q : Point) : List Nat := kinds.flatMap fun δ => if (before Q δ, Q) ∈ steps d r ∧ (before Q δ).1 = 0 ∧ Q.1 < d then [index d r (before Q δ, Q)] else []

variable (d r) in
/-- The errors that lead from the check `Q` to the far side. -/
def toFar (Q : Point) : List Nat := kinds.flatMap fun δ => if (Q, shift Q δ) ∈ steps d r ∧ 1 ≤ Q.1 ∧ (shift Q δ).1 = d then [index d r (Q, shift Q δ)] else []

variable (d r) in
/-- All errors of this kind, each with its check. -/
def shore (E : Point → List Nat) : List (Nat × Point) := (box d (d + 1) (d + r + 1)).flatMap fun Q => (E Q).map (·, Q)

variable (W d r) in
def nearGoal : Goal Point := ⟨fun P => W.near P.1, fun _ => true, shore d r (toNear d r)⟩
variable (W d r) in
def farGoal : Goal Point := ⟨fun P => W.far d P.1, fun _ => true, shore d r (toFar d r)⟩

private theorem mem_toNear (odd : d % 2 = 1) {Q : Point} {i : Nat} (h : i ∈ toNear d r Q) : Inner d r Q ∧ Q.1 = 1 ∧ (heavy W d r).w i = W.side := by
  obtain ⟨δ, hδ, h⟩ := List.mem_flatMap.1 h
  split at h
  · next h' =>
    obtain rfl := List.mem_singleton.1 h
    obtain ⟨mem, zero, low⟩ := h'
    obtain ⟨-, -, -, -, here, -⟩ := (mem_steps odd).1 mem
    have ends := step_ends odd mem
    simp only at ends
    refine ⟨⟨here, by omega, low⟩, by omega, ?_⟩
    rw [heavy_w mem, Weights.weight, if_pos (.inl zero)]
  · cases h

private theorem mem_toFar (odd : d % 2 = 1) {Q : Point} {i : Nat} (h : i ∈ toFar d r Q) : Inner d r Q ∧ Q.1 + 1 = d ∧ (heavy W d r).w i = W.side := by
  obtain ⟨δ, hδ, h⟩ := List.mem_flatMap.1 h
  split at h
  · next h' =>
    obtain rfl := List.mem_singleton.1 h
    obtain ⟨mem, one, last⟩ := h'
    obtain ⟨-, -, -, here, -⟩ := (mem_steps odd).1 mem
    have ends := step_ends odd mem
    simp only at ends
    refine ⟨⟨here, one, ends.2.1⟩, by omega, ?_⟩
    rw [heavy_w mem, Weights.weight, if_pos (.inr last)]
  · cases h

theorem near_fits (good : W.Good) (odd : d % 2 = 1) (hd : 3 ≤ d) : (nearGoal W d r).Fits (sides W d r good odd hd) (heavy W d r).near := by
  refine ⟨fun h => absurd h (by simp only [Net.near]; omega), fun _ P i a ha joins => ?_⟩
  have joins : (heavy W d r).joins i (heavy W d r).near a = true := Net.joins_symm ▸ joins
  have near := (sides W d r good odd hd).near_first i a joins
  obtain ⟨-, mem⟩ := (sides W d r good odd hd).first_all i a joins
  obtain ⟨Q, hQ, mem⟩ := List.mem_flatMap.1 mem
  obtain ⟨δ, hδ, mem⟩ := List.mem_flatMap.1 mem
  split at mem
  · next h =>
    obtain ⟨rfl, e⟩ := Prod.mk.inj (List.mem_singleton.1 mem)
    obtain ⟨here, one, low⟩ := (mem_grid odd (show 1 + 1 ≤ d + 1 by omega)).1 hQ
    have w : (heavy W d r).w (index d r (before Q δ, Q)) = W.side := by rw [heavy_w h.1, Weights.weight, if_pos (.inl h.2)]
    refine ⟨?_, ?_⟩
    · show W.near P.1 ≤ W.gap _ _ _ + _
      rw [w, show (sides W d r good odd hd).spot a = Q from e]
      have := Weights.level_gap (W := W) ((Q.1 : Int) - P.1) ((Q.2.1 : Int) - P.2.1) ((Q.2.2 : Int) - P.2.2)
      have := Nat.mul_le_mul_left W.level (show P.1 - 1 ≤ ((Q.1 : Int) - P.1).natAbs by omega)
      unfold Weights.near; omega
    · rw [e]
      refine List.mem_flatMap.2 ⟨Q, mem_box.2 (by simp only [Here] at here; omega), List.mem_map.2 ⟨_, List.mem_flatMap.2 ⟨δ, hδ, ?_⟩, rfl⟩⟩
      rw [if_pos ⟨h.1, h.2, by omega⟩]; exact List.mem_singleton_self _
  · cases mem

theorem far_fits (good : W.Good) (odd : d % 2 = 1) (hd : 3 ≤ d) : (farGoal W d r).Fits (sides W d r good odd hd) (heavy W d r).far := by
  refine ⟨fun h => absurd h (by simp only [Net.far]; omega), fun _ P i a ha joins => ⟨(sides W d r good odd hd).gap_far P i a ha joins, ?_⟩⟩
  have mem := (sides W d r good odd hd).last_all i a ha joins
  generalize e : (sides W d r good odd hd).spot a = Q at mem ⊢
  obtain ⟨δ, hδ, mem⟩ := List.mem_flatMap.1 mem
  rcases List.mem_append.1 mem with mem | mem
  · split at mem
    · next h =>
      obtain ⟨rfl, e⟩ := Prod.mk.inj (List.mem_singleton.1 mem)
      have last : (shift Q δ).1 = d := by
        split at e
        · assumption
        · cases e
      obtain ⟨-, -, -, here, -, low, -⟩ := (mem_steps odd).1 h.1
      refine List.mem_flatMap.2 ⟨Q, mem_box.2 (by simp only [Here] at here low; omega), List.mem_map.2 ⟨_, List.mem_flatMap.2 ⟨δ, hδ, ?_⟩, rfl⟩⟩
      rw [if_pos ⟨h.1, h.2, last⟩]; exact List.mem_singleton_self _
    · cases mem
  · split at mem
    · have := (Prod.mk.inj (List.mem_singleton.1 mem)).2; cases this
    · cases mem

variable (W d r) in
/-- **The two sides as goals.** -/
def twoSides (good : W.Good) (odd : d % 2 = 1) (hd : 3 ≤ d) : Sides (sides W d r good odd hd) where
  near := nearGoal W d r
  far := farGoal W d r
  near_fits := near_fits good odd hd
  far_fits := far_fits good odd hd
  near_free _ := rfl
  far_free _ := rfl

/-! ## The errors at a side, seen from a place -/

/-- **What a circuit has to meet**: all errors that lead from one check to a side have together at most the probability `x`. -/
structure Banks (d r : Nat) (q : Nat → Rat) (x : Rat) : Prop where
  near : ∀ Q, rsum (toNear d r Q) q ≤ x
  far : ∀ Q, rsum (toFar d r Q) q ≤ x

theorem shore_le (good : W.Good) (odd : d % 2 = 1) (hd : 3 ≤ d) {q : Nat → Rat} (q₀ : ∀ i, 0 ≤ q i) {E : Point → List Nat} {l : Nat} {x : Rat} (x₀ : 0 ≤ x)
    (on : ∀ Q, ∀ i ∈ E Q, Inner d r Q ∧ Q.1 = l ∧ (heavy W d r).w i = W.side) (le : ∀ Q, rsum (E Q) q ≤ x) {ρ : Nat} {A : Point} (hA : Inner d r A) (m : Int) {J : Nat} (hJ : d + r ≤ J) :
    rsum ((shore d r E).filter fun s => decide (ρ ≤ (sides W d r good odd hd).gap A s.2)) (fun s => if ((sides W d r good odd hd).gap A s.2 : Int) - (heavy W d r).w s.1 ≤ m then q s.1 else 0) ≤
      rsum (offsets (d - 2) J) fun v => if v.1 = (A.1 : Int) - l ∧ ρ ≤ W.gapOf v ∧ (W.gapOf v : Int) - W.side ≤ m then x else 0 := by
  obtain ⟨f, hf⟩ : ∃ f : Int × Int × Int → Rat, ∀ v, f v = if v.1 = (A.1 : Int) - l ∧ ρ ≤ W.gapOf v ∧ (W.gapOf v : Int) - W.side ≤ m then x else 0 := ⟨_, fun _ => rfl⟩
  have pos (v : Int × Int × Int) : 0 ≤ f v := by rw [hf]; split; exact x₀; exact Rat.le_refl
  refine Rat.le_trans ?_ (le_of_same (rsum_congr fun v _ => hf v))
  refine Rat.le_trans ?_ (offsets_more hJ pos)
  rw [rsum_offsets]
  refine Rat.le_trans ?_ (box_back hA hd (f := fun X Y Z => f (X, Y, Z)) fun _ _ _ => pos _)
  rw [rsum_where, shore, rsum_flatMap]
  refine rsum_le fun Q _ => ?_
  rw [rsum_map]
  by_cases some : E Q = []
  · rw [some, rsum_nil]
    split
    · exact pos _
    · exact Rat.le_refl
  obtain ⟨i, hi⟩ := List.exists_mem_of_ne_nil _ some
  obtain ⟨inner, level, -⟩ := on Q i hi
  have gaps : (sides W d r good odd hd).gap A Q = W.gapOf ((A.1 : Int) - Q.1, (A.2.1 : Int) - Q.2.1, (A.2.2 : Int) - Q.2.2) := by
    show W.gap _ _ _ = W.gap _ _ _
    rw [show ((Q.1 : Int) - A.1) = -(A.1 - Q.1) by omega, show ((Q.2.1 : Int) - A.2.1) = -(A.2.1 - Q.2.1) by omega, show ((Q.2.2 : Int) - A.2.2) = -(A.2.2 - Q.2.2) by omega, Weights.gap_neg]
  rw [if_pos (by simp only [Inner, Here] at inner; omega)]
  simp only [decide_eq_true_eq, gaps, hf]
  by_cases h : ρ ≤ W.gapOf ((A.1 : Int) - Q.1, (A.2.1 : Int) - Q.2.1, (A.2.2 : Int) - Q.2.2) ∧ (W.gapOf ((A.1 : Int) - Q.1, (A.2.1 : Int) - Q.2.1, (A.2.2 : Int) - Q.2.2) : Int) - W.side ≤ m
  · rw [if_pos ⟨by omega, h.1, h.2⟩]
    refine Rat.le_trans (rsum_le fun i _ => ?_) (le Q)
    split
    · split
      · exact Rat.le_refl
      · exact q₀ _
    · exact q₀ _
  · rw [if_neg fun h' => h h'.2, rsum_congr (g := fun _ => 0) fun i hi => ?_, rsum_zero]
    · exact Rat.le_refl
    split
    · next far => rw [if_neg]; rw [(on Q i hi).2.2]; exact fun near => h ⟨far, near⟩
    · rfl

namespace Plan
variable {P : Plan} {fees : List Nat}

theorem spot_level (rows : P.frame.α = 1 ∧ P.frame.β = 0 ∧ P.frame.γ = 0) (A : Point) : P.frame.spot A = A.1 := by
  simp only [Frame.spot, phi, rows.1, rows.2.1, rows.2.2]; omega

theorem lastly_near (good : W.Good) (odd : d % 2 = 1) (hd : 3 ≤ d) {q : Nat → Rat} (q₀ : ∀ i, 0 ≤ q i) {n : Nat} (banks : Banks d r q ((n : Rat) / P.den)) (rows : P.frame.α = 1 ∧ P.frame.β = 0 ∧ P.frame.γ = 0)
    {ρ : Nat} {A : Point} (hA : Inner d r A) (m : Int) {J : Nat} (hJ : d + r ≤ J) :
    lastly (r := r) good odd hd q (nearGoal W d r) ρ A m ≤ P.exits W (d - 2) J n ρ (sight P.frame false 0 A) m := by
  refine Rat.le_trans (shore_le good odd hd q₀ (l := 1) (ratio_nonneg _ _) (fun Q i hi => mem_toNear odd hi) banks.near hA m hJ) (le_of_same ?_)
  unfold exits sight
  rw [spot_level rows]
  simp only [Bool.false_eq_true, if_false, Int.zero_add]
  rfl

theorem lastly_far (good : W.Good) (odd : d % 2 = 1) (hd : 3 ≤ d) {q : Nat → Rat} (q₀ : ∀ i, 0 ≤ q i) {n : Nat} (banks : Banks d r q ((n : Rat) / P.den)) (rows : P.frame.α = 1 ∧ P.frame.β = 0 ∧ P.frame.γ = 0)
    {ρ : Nat} {A : Point} (hA : Inner d r A) (m : Int) {J : Nat} (hJ : d + r ≤ J) :
    lastly (r := r) good odd hd q (farGoal W d r) ρ A m ≤ P.exits W (d - 2) J n ρ (sight P.frame true d A) m := by
  refine Rat.le_trans (shore_le good odd hd q₀ (l := d - 1) (ratio_nonneg _ _) (fun Q i hi => by have := mem_toFar (W := W) odd hi; exact ⟨this.1, by omega, this.2.2⟩) banks.far hA m hJ) (le_of_same ?_)
  unfold exits sight
  rw [spot_level rows, ← mirror_offsets]
  refine rsum_congr fun v _ => ?_
  have : W.gapOf (-v.1, -v.2.1, -v.2.2) = W.gapOf v := Weights.gap_neg ..
  rw [this]
  simp only [if_true]
  by_cases h : ρ ≤ W.gapOf v ∧ (W.gapOf v : Int) - W.side ≤ m
  · by_cases h' : v.1 = (d : Int) - A.1 - 1
    · rw [if_pos ⟨by omega, h⟩, if_pos ⟨h', h⟩]
    · rw [if_neg fun x => h' (by have := x.1; omega), if_neg fun x => h' x.1]
  · rw [if_neg fun x => h x.2, if_neg fun x => h x.2]

/-! ## The program -/

/-- The digits of `R`, `Q` and `t` together are not larger than those of `A`. -/
noncomputable def rowsFit (b n R Q t A : Nat) : Bool := slight (high b n (b - 3)) R && slight (high b n (b - 3)) Q && slight (high b n (b - 3)) t && under (high b n (b - 1)) (Nat.add (Nat.add R Q) t) A

theorem rowsFit_spec {b n R Q t A : Nat} (hb : 3 ≤ b) (hR : R < (2 ^ b) ^ n) (hQ : Q < (2 ^ b) ^ n) (ht : t < (2 ^ b) ^ n) (hA : A < (2 ^ b) ^ n) (h : rowsFit b n R Q t A = true) (j : Nat) :
    dig (2 ^ b) R j + dig (2 ^ b) Q j + dig (2 ^ b) t j ≤ dig (2 ^ b) A j := by
  simp only [rowsFit, Bool.and_eq_true] at h
  obtain ⟨⟨⟨h₁, h₂⟩, h₃⟩, h₄⟩ := h
  have a := slight_lt (by omega) hR h₁
  have c := slight_lt (by omega) hQ h₂
  have e := slight_lt (by omega) ht h₃
  have half : 2 ^ (b - 3) * 4 = 2 ^ (b - 1) := by rw [show b - 1 = b - 3 + 2 by omega, Nat.pow_add]
  have whole : 2 ^ (b - 1) * 2 = 2 ^ b := by rw [← Nat.pow_succ]; congr 1; omega
  have sum := dig_add (E := 2 ^ b) (A := R) (B := Q) fun i => by have := a i; have := c i; omega
  have sum' := dig_add (E := 2 ^ b) (A := R + Q) (B := t) fun i => by rw [sum]; have := a i; have := c i; have := e i; omega
  have := under_le (A := R + Q + t) (by omega) (fun i => by rw [sum', sum]; have := a i; have := c i; have := e i; omega) hA h₄ j
  rwa [sum', sum] at this

variable (P W) in
/-- **The program for the two sides**: `T` has a row for each number `1, …, d - 1` of levels to the side; the first number is for the loss `L - 1`, which has the position `i`. -/
noncomputable def shores (d : Nat) (fees : List Nat) (N ρ i n : Nat) (T : List (List Nat)) : Bool :=
  force (P.tailRow i n) fun t => (Nat.blt t (2 ^ (P.frame.bits * n)) && lowRow P.frame.bits ((List.range n).map fun j => P.tailAt (i + j))) && P.run W (d - 2) fees ρ (P.ashore W d N) fun G Y =>
    force (P.beach W W.side 1 (Nat.mul N (2 ^ P.fine)) G) fun B => allOf (List.range (d - 1)) fun k => force (P.tableRow (T.getD k [])) fun A => (lowRow P.frame.bits (T.getD k []) && Nat.blt A (2 ^ (P.frame.bits * n))) &&
      rowsFit P.frame.bits n (cutOut P.frame.bits n B (pos (P.frame.len W) P.frame.m (k + 1 : Nat) i)) (cutOut P.frame.bits n Y (pos (P.frame.len W) P.frame.m (k + 1 : Nat) (i + W.top + 1))) t A

variable (P W) in
/-- What the numbers of a plan have to fulfil, for the sides as goals. -/
def Coasting (d : Nat) (fees : List Nat) (N : Nat) (c₀ b : Rat) (ρ i n : Nat) : Prop := P.Small W (d - 2) fees ∧ P.Firm W (d - 2) fees c₀ ∧ ρ ≤ P.frame.cut ∧ P.Coastal W d (d - 2) N ∧ 1 + b ≤ c₀ ∧ 0 ≤ b ∧
  ((N : Rat) / P.den * ((P.steep : Rat) / P.flat) ^ W.side * P.every W (d - 2) P.steep P.flat P.lower ≤ b ∧ (N : Rat) / P.den * ((P.rise : Rat) / P.fall) ^ W.side * P.every W (d - 2) P.rise P.fall P.upper ≤ b) ∧
  P.frame.cut ≤ i ∧ i + n ≤ P.frame.cut + P.frame.size

private theorem of_blt {a b : Nat} (h : Nat.blt a b = true) : a < b := Nat.le_of_ble_eq_true h

/-- **What `shores` says**, for a goal that is a side. -/
theorem shores_spec (good : W.Good) (odd : d % 2 = 1) (hd : 3 ≤ d) {q : Nat → Rat} (hq : Fees d r q fees (1 / P.den)) {N ρ i n : Nat} {c₀ b : Rat} {T : List (List Nat)} (ready : P.Coasting W d fees N c₀ b ρ i n)
    (h : P.shores W d fees N ρ i n T = true) (G : Goal Point) (back : Bool) (c : Int)
    (level : ∀ A, Inner d r A → 1 ≤ sight P.frame back c A ∧ sight P.frame back c A < d ∧ G.reach A = W.near (sight P.frame back c A).toNat)
    (ends : ∀ {J : Nat}, d + r ≤ J → ∀ ρ A, Inner d r A → ∀ m, lastly (r := r) good odd hd q G ρ A m ≤ P.exits W (d - 2) J N ρ (sight P.frame back c A) m)
    {A : Point} (hA : Inner d r A) (k : Nat) {j : Nat} (hj : j < n) :
    upTo q (arcs (sides W d r good odd hd) G ρ k A) (P.lossAt (i + j)) * (P.den * (2 ^ P.fine : Nat)) ≤ ((T.getD ((sight P.frame back c A).toNat - 1) []).getD j 0 : Nat) := by
  obtain ⟨small, firm, long, C, hc, b₀, two, low, high⟩ := ready
  have m₀ := small.fits.m₀
  have hlen : P.frame.len W = P.frame.cut + P.frame.size + W.top + 1 := rfl
  have bits := small.bits
  rw [shores, force_eq, Bool.and_eq_true, Bool.and_eq_true] at h
  obtain ⟨⟨tLt, tLow⟩, h⟩ := h
  let J := max (d + r) P.frame.layers
  have hJ : d + r ≤ J := Nat.le_max_left _ _
  have hJ' : P.frame.layers ≤ J := Nat.le_max_right _ _
  obtain ⟨H, Y, rings, checks⟩ := run_ring small firm long (fun sums => coast_based (J := J) (by omega) hJ' small firm C hc b₀ two sums) h
  obtain ⟨l₁, l₂, -⟩ := level A hA
  obtain ⟨t, ht⟩ : ∃ t : Nat, sight P.frame back c A = (t + 1 : Nat) := ⟨(sight P.frame back c A).toNat - 1, by omega⟩
  rw [force_eq] at checks
  have checks := allOf_spec checks t (List.mem_range.2 (by omega))
  simp only [force_eq, Bool.and_eq_true] at checks
  obtain ⟨⟨aLow, aLt⟩, checks⟩ := checks
  have row := rowsFit_spec (by omega) (cutOut_lt _ _ _ _) (cutOut_lt _ _ _ _) (by rw [← Nat.pow_mul]; exact of_blt tLt) (by rw [← Nat.pow_mul]; exact of_blt aLt) checks j
  rw [cutOut_dig _ _ _ _ hj, cutOut_dig _ _ _ _ hj] at row
  have tail : dig (2 ^ P.frame.bits) (P.tailRow i n) j = P.tailAt (i + j) := by
    have := tableRow_dig tLow j
    rw [show ((List.range n).map fun j => P.tailAt (i + j)).getD j 0 = P.tailAt (i + j) by simp [List.getD_eq_getElem?_getD, hj]] at this
    exact this
  rw [tail, show dig (2 ^ P.frame.bits) (P.tableRow (T.getD t [])) j = _ from tableRow_dig aLow j,
    show pos (P.frame.len W) P.frame.m ((t + 1 : Nat) : Int) (i + W.top + 1) + j = pos (P.frame.len W) P.frame.m ((t + 1 : Nat) : Int) (i + j + W.top + 1) by unfold pos; omega,
    show pos (P.frame.len W) P.frame.m ((t + 1 : Nat) : Int) i + j = pos (P.frame.len W) P.frame.m ((t + 1 : Nat) : Int) (i + j) by unfold pos; omega] at row
  have starts : ∀ A, Inner d r A → ∀ m : Int, (if G.free A = true ∧ (G.reach A : Int) ≤ m then 1 else 0) + lastly (r := r) good odd hd q G 0 A m ≤ P.coast W d (d - 2) J N (sight P.frame back c A) m := by
    intro A hA m
    obtain ⟨l₁, l₂, e⟩ := level A hA
    unfold coast
    refine Rat.le_trans ?_ (le_of_same (if_pos ⟨l₁, l₂⟩).symm)
    refine add_le ?_ (ends hJ 0 A hA m)
    rw [e]
    split
    · next h => rw [if_pos h.2]; exact Rat.le_refl
    · split
      · decide
      · exact Rat.le_refl
  have bound := arcs_ring good odd hd hq G back c rings starts hA k (i := i + j) (by omega) (by omega)
  have G₀ := gapNumber_over (W := W) small.fits
  have total : bulk P.frame.E (P.frame.len W * P.frame.m) (gapNumber W P.frame (d - 2)) ≤ _ := gapNumber_bulk small.fits
  have hG : Over P.frame.E (P.frame.len W * P.frame.m) (P.gapsFrom W (d - 2) ρ) (gapTerms W P.frame (d - 2) ρ) := gaps_from (D := d - 2) (by omega) small.fits.cut long G₀
  have out := exits_dig (W := W) (d := d) (J := J) (k := sight P.frame back c A) (i := i + j) (by omega) hJ' C m₀ (by omega) small.den₀ firm.2.2.2.2.2.2.2 hG (Nat.le_trans bulk_land total) (by omega)
  have last := Rat.mul_le_mul_of_nonneg_right (ends hJ ρ A hA (P.lossAt (i + j))) (Rat.mul_nonneg (Rat.natCast_nonneg (a := P.den)) (Rat.natCast_nonneg (a := 2 ^ P.fine)))
  refine Rat.le_trans bound (Rat.le_trans (Rat.add_le_add_right.2 (Rat.le_trans last out)) ?_)
  rw [ht] at out ⊢
  rw [← Rat.natCast_add, ← Rat.natCast_add, ← Nat.add_assoc]
  exact Rat.natCast_le_natCast.2 row

/-- **The arcs to the near side.** -/
theorem near_spec (good : W.Good) (odd : d % 2 = 1) (hd : 3 ≤ d) {q : Nat → Rat} (hq : Fees d r q fees (1 / P.den)) {N ρ i n : Nat} (banks : Banks d r q ((N : Rat) / P.den)) {c₀ b : Rat} {T : List (List Nat)}
    (ready : P.Coasting W d fees N c₀ b ρ i n) (h : P.shores W d fees N ρ i n T = true) {A : Point} (hA : Inner d r A) (k : Nat) {j : Nat} (hj : j < n) :
    upTo q (arcs (sides W d r good odd hd) (nearGoal W d r) ρ k A) (P.lossAt (i + j)) * (P.den * (2 ^ P.fine : Nat)) ≤ ((T.getD (A.1 - 1) []).getD j 0 : Nat) := by
  have rows := ready.2.2.2.1.rows
  have at_ (A : Point) : sight P.frame false 0 A = A.1 := by unfold sight; rw [spot_level rows]; simp
  have := shores_spec good odd hd hq ready h (nearGoal W d r) false 0 (fun A hA => by rw [at_]; exact ⟨by have := hA.2.1; omega, by have := hA.2.2; omega, rfl⟩)
    (fun hJ ρ A hA m => lastly_near good odd hd hq.nonneg banks rows hA m hJ) hA k hj
  rwa [at_, Int.toNat_natCast] at this

/-- **The arcs to the far side.** -/
theorem far_spec (good : W.Good) (odd : d % 2 = 1) (hd : 3 ≤ d) {q : Nat → Rat} (hq : Fees d r q fees (1 / P.den)) {N ρ i n : Nat} (banks : Banks d r q ((N : Rat) / P.den)) {c₀ b : Rat} {T : List (List Nat)}
    (ready : P.Coasting W d fees N c₀ b ρ i n) (h : P.shores W d fees N ρ i n T = true) {A : Point} (hA : Inner d r A) (k : Nat) {j : Nat} (hj : j < n) :
    upTo q (arcs (sides W d r good odd hd) (farGoal W d r) ρ k A) (P.lossAt (i + j)) * (P.den * (2 ^ P.fine : Nat)) ≤ ((T.getD (d - A.1 - 1) []).getD j 0 : Nat) := by
  have rows := ready.2.2.2.1.rows
  have at_ (A : Point) (hA : Inner d r A) : sight P.frame true d A = (d - A.1 : Nat) := by unfold sight; rw [spot_level rows]; have := hA.2.2; simp only [if_true]; omega
  have := shores_spec good odd hd hq ready h (farGoal W d r) true d (fun A hA => by
      have h₁ := hA.2.1
      have h₂ := hA.2.2
      rw [at_ A hA]; refine ⟨by omega, by omega, ?_⟩
      show W.side + W.level * _ = W.side + W.level * _
      rw [Int.toNat_natCast, show d - 1 - A.1 = d - A.1 - 1 by omega])
    (fun hJ ρ A hA m => lastly_far good odd hd hq.nonneg banks rows hA m hJ) hA k hj
  rwa [at_ A hA, Int.toNat_natCast] at this
end Plan
end LerProof.Memory
