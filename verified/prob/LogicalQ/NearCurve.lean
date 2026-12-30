import LogicalQ.NearInside
/-!
# Both ends for a decoder with other weights

`Between W low x d r w` says that the weights `w` of the decoder are, up to one factor, between two tables.  For every decoder that answers with a lightest set for such weights:

* `memory_curve_near`: another value than the flip of `Z̄` has probability at most `(r + 1) · p ^ h · (a₀ + a₁ p + …)`, for every `p ≤ p₀` and every number of rounds;
* `memory_inside_near`: and from `s` rounds on `p ^ h · (m₀ + m₁ p + …)` less, for the ways that leave the memory;
* `memory_meets_near`: and at least `calm(p, r) · p ^ h · (u (r + 1) - v)`.  The numbers are those of `Meets`, if there is place for the slack `2 x`.
-/
namespace LerProof
open DecoderProof
namespace Memory
variable {W : Weights} {low : List Nat} {d r x : Nat}

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

/-- The graph of the memory with the weights `w` -/
abbrev graphOf (d r : Nat) (w : Nat → Nat) : Graph := Net.graph { net d r with w := w }

/-! ## The upper end -/

/-- **The upper end**, on the graph -/
theorem near_every {E : Reach} {p₀ : Rat} {as : List Rat} (fair : W.Fair low x)
    (H : CountedNear W d (2 * x) E (Curve E.errors ((d + 1) / 2) (((E.den : Rat) / E.num) ^ W.top) p₀ as) = true) (odd : d % 2 = 1) (hd : 3 ≤ d) {p : Rat} (p₁ : 0 ≤ p) (small : p ≤ p₀)
    {w : Nat → Nat} (between : Between W low x d r w) {Pr : (Choice → Prop) → Rat} (cover : ∀ (𝓕 : List (List Nat)) {A : Choice → Prop},
      (∀ e, A e → ∃ F ∈ 𝓕, F.Nodup ∧ ∀ i ∈ F, e i = true) → Pr A ≤ rsum 𝓕 (wgt fun i => p * price d r i)) :
    Pr (Net.Bad { net d r with w := w } 0) ≤ (r + 1) * (p ^ ((d + 1) / 2) * poly as p) := by
  obtain ⟨K, all⟩ := net_ways_near (r := r) fair.1 odd hd p₁ cover fun e he => crossed fair odd hd between he
  have r₀ : (0 : Rat) ≤ r + 1 := by have := Rat.natCast_nonneg (a := r); grind
  refine Rat.le_trans all (Rat.mul_le_mul_of_nonneg_left ?_ r₀)
  by_cases zero : p = 0
  · have none (n : Nat) : (0 : Rat) ^ (n + 1) = 0 := by rw [Rat.pow_succ, Rat.mul_zero]
    rw [zero, show (d + 1) / 2 = (d + 1) / 2 - 1 + 1 by omega, none, Rat.zero_mul]
    refine le_of_same ((rsum_congr (g := fun _ => 0) fun n _ => ?_).trans (rsum_zero _))
    rw [show (0 : Rat) / 15 = 0 by decide +kernel, none, Rat.zero_mul]
  · exact sum_near H odd hd (by grind) small (fun n => crossing_nonneg (upto_nonneg _) n) (fun n => ⟨_, Rat.le_refl⟩) K

/-- An answer that is not there or has another bit 0 is another answer. -/
private theorem other_ne (l : Nat) (o : Option Nat) : (if otherBit l o then (1 : Rat) else 0) ≤ ind (o ≠ some l) := by
  split
  · rename_i h
    refine le_of_same (ind_true fun e => ?_).symm
    rw [e, otherBit, Bool.xor_self] at h; cases h
  · exact ind_nonneg _

/-! ## The lower end -/

/-- The weights with the smallest number at a side: what has to be climbed -/
abbrev Weights.lowest (W : Weights) (low : List Nat) (x : Nat) : Weights := { W with mid := low, side := W.side - x }

theorem Weights.Fair.good (fair : W.Fair low x) : (W.lowest low x).Good := ⟨Nat.sub_pos_of_lt fair.2.2, fair.2.1.2⟩

theorem height_low (small : x < W.side) (l : Nat) (h : l + 1 < d) : W.height d (l + 1) = (W.lowest low x).height d (l + 1) + x := by
  induction l with
  | zero =>
    show 0 + W.ledge d 0 = 0 + (W.lowest low x).ledge d 0 + x
    rw [show W.ledge d 0 = W.side from if_pos (.inl rfl), show (W.lowest low x).ledge d 0 = W.side - x from if_pos (.inl rfl)]; omega
  | succ l ih =>
    show W.height d (l + 1) + W.ledge d (l + 1) = (W.lowest low x).height d (l + 1) + (W.lowest low x).ledge d (l + 1) + x
    rw [ih (by omega), show W.ledge d (l + 1) = W.level from if_neg (by omega), show (W.lowest low x).ledge d (l + 1) = W.level from if_neg (by omega)]; omega

/-- Two times the slack is what the height loses. -/
theorem height_lowest (small : x < W.side) (hd : 2 ≤ d) : W.height d d = (W.lowest low x).height d d + 2 * x := by
  obtain ⟨l, rfl⟩ : ∃ l, d = l + 1 + 1 := ⟨d - 2, by omega⟩
  show W.height (l + 1 + 1) (l + 1) + W.ledge (l + 1 + 1) (l + 1) = (W.lowest low x).height (l + 1 + 1) (l + 1) + (W.lowest low x).ledge (l + 1 + 1) (l + 1) + 2 * x
  rw [height_low (low := low) small l (by omega), show W.ledge (l + 1 + 1) (l + 1) = W.side from if_pos (.inr rfl),
    show (W.lowest low x).ledge (l + 1 + 1) (l + 1) = W.side - x from if_pos (.inr rfl)]; omega

section
variable (good : W.Good) (odd : d % 2 = 1) (hd : 2 ≤ d)
include good odd hd

/-- What a step climbs, for the heights of the weights `W` -/
private theorem climb_near {e : Point × Point} (he : e ∈ steps d r) :
    (net d r).climb (nodeHeight W d r) (index d r e) = (if e.2.1 = e.1.1 then 0 else W.ledge d e.1.1) ∧
      (if e.2.1 = e.1.1 then 0 else W.ledge d e.1.1) ≤ W.weight d e := by
  obtain ⟨h₁, h₂, h₃, h₄, h₅, h₆, h₇, h₈⟩ := ends_cases (r := r) odd hd he
  obtain ⟨g₁, g₂, g₃, g₄, g₅⟩ := step_ends odd he
  have low : nodeHeight W d r (number d r e.1) = W.height d e.1.1 := by
    unfold nodeHeight
    by_cases z : e.1.1 = 0
    · rw [if_pos (h₃.2 z), z]; rfl
    · rw [if_neg fun h => z (h₃.1 h), if_neg h₂, h₄ (h₁.2 (by omega))]
  have high : nodeHeight W d r (number d r e.2) = W.height d e.2.1 := by
    unfold nodeHeight
    rw [if_neg h₆]
    by_cases z : e.2.1 = d
    · rw [if_pos (h₇.2 z), z]
    · rw [if_neg fun h => z (h₇.1 h), h₈ (h₅.2 (by omega))]
  constructor
  · rw [Net.climb, net_u he, net_v he, low, high]
    split
    · next h => rw [h]; omega
    · next h =>
      rw [show e.2.1 = e.1.1 + 1 by omega]
      show W.height d e.1.1 - (W.height d e.1.1 + W.ledge d e.1.1) + (W.height d e.1.1 + W.ledge d e.1.1 - W.height d e.1.1) = _
      omega
  · split
    · exact Nat.zero_le _
    · next h =>
      obtain ⟨δ, hδ, h', _⟩ := (mem_steps odd).1 he
      have one : e.2.1 = e.1.1 + δ.1 := congrArg Prod.fst h'
      rw [show e = (e.1, shift e.1 δ) from Prod.ext rfl h', weight_shift]
      have := (good.2 δ hδ).2.1
      have unit : δ.1 = 1 := by omega
      simp only [Weights.ledge, Weights.heft, unit]
      split
      · exact Nat.le_refl _
      · rw [unit, Nat.mul_one] at this; exact this
end

/-- The weights do not change what is seen of the edges. -/
theorem graph_marks (w : Nat → Nat) (y : Choice) : (net d r).graph.syndrome y = (graphOf d r w).syndrome y ∧ (net d r).graph.observables y = (graphOf d r w).observables y := by
  have all : ∀ (l : List Nat) (f f' : Nat → Edge), (∀ i, (f i).dets = (f' i).dets ∧ (f i).obs = (f' i).obs) →
      ∀ y, Graph.syndrome (l.map f) y = Graph.syndrome (l.map f') y ∧ Graph.observables (l.map f) y = Graph.observables (l.map f') y := by
    intro l f f' h
    induction l with
    | nil => exact fun _ => ⟨rfl, rfl⟩
    | cons i l ih => intro y; simp only [List.map_cons, Graph.syndrome, Graph.observables, h i, ih, and_self]
  exact all (List.range (net d r).m) (fun i => ⟨(net d r).w i, [(net d r).u i, (net d r).v i].filter (· < (net d r).n), if (net d r).inc i (net d r).near then [0] else []⟩)
    (fun i => ⟨w i, [(net d r).u i, (net d r).v i].filter (· < (net d r).n), if (net d r).inc i (net d r).near then [0] else []⟩) (fun _ => ⟨rfl, rfl⟩) y

private theorem twin_values (u n : Nat) : (u ^^^ 2 ^ n) % 2 ^ n = u % 2 ^ n ∧ (u ^^^ 2 ^ n) / 2 ^ n ≠ u / 2 ^ n := by
  constructor
  · refine Nat.eq_of_testBit_eq fun i => ?_
    rw [Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow, Nat.testBit_xor, Nat.testBit_two_pow]
    by_cases h : i < n
    · rw [decide_eq_false (show ¬ n = i by omega), Bool.xor_false]
    · rw [decide_eq_false h]; rfl
  · intro e
    have := congrArg (·.testBit 0) e
    simp only [Nat.testBit_div_two_pow, Nat.zero_add, Nat.testBit_xor, Nat.testBit_two_pow_self] at this
    cases h : u.testBit n <;> simp [h] at this

private theorem climb_times (N : Net) (a : Nat) (y : Nat → Nat) (i : Nat) : N.climb (fun n => a * y n) i = a * N.climb y i := by
  simp only [Net.climb, Nat.mul_add, Nat.mul_sub]

/-- **`cut_steps` for weights between the tables**: the steps `k` make the same changes and the other `L`, and there is place for the slack. -/
theorem cut_steps_near (fair : W.Fair low x) (odd : d % 2 = 1) (hd : 2 ≤ d) {w : Nat → Nat} (between : Between W low x d r w) {k : List (Point × Point)}
    (hk : ∀ e ∈ k, e ∈ steps d r) (small : (k.map (W.cost d)).sum + 2 * x < W.height d d) {v : Nat}
    (closes : xors (k.map (sign d r)) = v ^^^ 2 ^ (net d r).n) {y : Choice} (best : (graphOf d r w).Best (v % 2 ^ (net d r).n) y) :
    (graphOf d r w).observables y ≠ v / 2 ^ (net d r).n := by
  let N : Net := { net d r with w := w }
  let L := W.lowest low x
  have ok : N.Ok := by
    refine Net.Between.ok between (fun i hi => ?_) (net_ok odd hd)
    have := (heavy_ok (r := r) fair.good odd hd).pos i hi
    refine Nat.lt_of_lt_of_le this ?_
    show Weights.weight (W.lowest low x) d _ ≤ Weights.least W low x d _
    unfold Weights.least Weights.weight; split <;> exact Nat.le_refl _
  obtain ⟨a, ha, h⟩ := between
  let c := Net.toggle quiet (k.map (index d r))
  have hk' : ∀ i ∈ k.map (index d r), i < N.m := fun i hi => by
    obtain ⟨e, he, rfl⟩ := List.mem_map.1 hi; exact index_lt (hk e he)
  have bad : ¬ N.Bad 0 c := by
    refine Net.cut_bad ok (y := fun n => a * nodeHeight L d r n) (fun i hi => ?_) hk' ?_
    · obtain ⟨e, he, rfl⟩ := edge_step (d := d) (r := r) hi
      have step := climb_near fair.good odd hd he
      show N.climb _ _ ≤ w _
      rw [climb_times]
      refine Nat.le_trans (Nat.mul_le_mul_left a (Nat.le_trans (Nat.le_of_eq step.1) step.2)) (Nat.le_trans (Nat.le_of_eq ?_) (h _ hi).1)
      show a * _ = a * Weights.least W low x d ((steps d r).getD _ default)
      rw [steps_index he, Weights.least, Weights.weight, Weights.weight]; split <;> rfl
    · have far : nodeHeight L d r N.far = L.height d d := by
        show nodeHeight L d r (net d r).far = _
        rw [nodeHeight, if_neg (by simp only [Net.far, Net.near]; omega), if_pos rfl]
      have near : nodeHeight L d r N.near = 0 := if_pos rfl
      show a * nodeHeight L d r N.near + _ < a * nodeHeight L d r N.far
      rw [far, near, Nat.mul_zero, Nat.zero_add, List.map_map]
      have tall : W.height d d = L.height d d + 2 * x := height_lowest fair.2.2 hd
      refine Nat.lt_of_le_of_lt (m := a * (k.map (W.cost d)).sum) ?_ (Nat.mul_lt_mul_of_pos_left (by omega) ha)
      clear small closes c hk' tall
      induction k with
      | nil => exact Nat.le_refl _
      | cons e k ih =>
        obtain ⟨he, hk⟩ := List.forall_mem_cons.1 hk
        have rest := ih hk
        have step := climb_near fair.good odd hd he
        have most := (h _ (index_lt he)).2
        simp only [steps_index he] at most
        have one : w (index d r e) + a * N.climb (nodeHeight L d r) (index d r e) ≤ a * W.cost d e := by
          rw [show N.climb (nodeHeight L d r) (index d r e) = _ from step.1]
          refine Nat.le_trans (Nat.add_le_add_right most _) ?_
          rw [← Nat.mul_add]
          refine Nat.mul_le_mul_left a ?_
          obtain ⟨-, g₂, g₃, g₄, g₅⟩ := step_ends odd he
          have side := fair.2.2
          rw [Weights.cost, Weights.most]
          by_cases s : e.1.1 = 0 ∨ e.2.1 = d
          · rw [if_pos s, if_neg (by omega), if_neg (by omega), Weights.weight, if_pos s, Weights.ledge, Weights.ledge, if_pos (by omega), if_pos (by omega)]
            show W.side + x + (W.side - x) ≤ _; omega
          · rw [if_neg s]
            refine Nat.add_le_add_left ?_ _
            split
            · exact Nat.le_refl _
            · rw [Weights.ledge, Weights.ledge, if_neg (by omega), if_neg (by omega)]; exact Nat.le_refl _
        simp only [List.map_cons, List.sum_cons, Function.comp_apply, Nat.mul_add] at rest ⊢
        rw [climb_times]
        exact Nat.add_le_add one rest
  have marks := graph_marks (d := d) (r := r) w c
  have lt : (graphOf d r w).syndrome c < 2 ^ (net d r).n := Net.seen_lt (N := N) c
  have seen := (pick_toggle k hk).symm.trans (pick_signs odd hd c)
  rw [closes, marks.1, marks.2] at seen
  obtain ⟨below, above⟩ := twin_values v (net d r).n
  rw [seen, Nat.mul_add_mod, Nat.mod_eq_of_lt lt] at below
  rw [seen, Nat.mul_add_div (Nat.two_pow_pos _), Nat.div_eq_of_lt lt, Nat.add_zero] at above
  intro same
  exact bad (ambiguous_bad Net.names c ⟨y, below ▸ best, fun e => above (e.symm.trans same)⟩)

namespace Ways

/-- `within_sure`, with place for the slack `c` -/
theorem within_spare {h j c : Nat} (fits : j + W.stages d 0 d + c < W.height d d + h * max (W.side + W.side) (W.steep + W.level)) {T : List (Point × Point)}
    (is : Within W d h j none 0 T) : ∃ y, W.gaps none T = some y ∧ y + W.stages d 0 d + c < W.height d d + W.taken d T := by
  obtain ⟨x, g, le, rfl⟩ := is
  refine ⟨x, g, ?_⟩
  have : ∀ T : List (Point × Point), W.taken d T + (T.map fun e => W.loss d e.1.1).sum = T.length * max (W.side + W.side) (W.steep + W.level) := by
    intro T
    induction T with
    | nil => simp [Weights.taken]
    | cons e T ih =>
      have : W.stage d e.1.1 ≤ max (W.side + W.side) (W.steep + W.level) := by unfold Weights.stage; split <;> omega
      rw [Weights.taken] at ih ⊢
      rw [List.map_cons, List.map_cons, List.sum_cons, List.sum_cons, List.length_cons, Nat.succ_mul, ← ih, Weights.loss]; omega
  have := this T
  rw [Nat.zero_add] at fits
  omega

/-- **Every lightest set for such errors has `L(C) ≠ L(T)`**, for all weights between the tables. -/
theorem sure_other_near (fair : W.Fair low x) (odd : d % 2 = 1) (hd : 2 ≤ d) {w : Nat → Nat} (between : Between W low x d r w) {T : List (Point × Point)}
    (all : ∀ e ∈ T, e ∈ steps d r) (rise : Rising 0 T) (sure : ∃ y, W.gaps none T = some y ∧ y + W.stages d 0 d + 2 * x < W.height d d + W.taken d T)
    {y : Choice} (best : (graphOf d r w).Best (xors (T.map (sign d r)) % 2 ^ (net d r).n) y) :
    (graphOf d r w).observables y ≠ xors (T.map (sign d r)) / 2 ^ (net d r).n := by
  obtain ⟨z, h, small⟩ := sure
  obtain ⟨c, ⟨k, hk, seen, cost⟩, le⟩ := gaps_joined (r := r) (o := none) odd all rise nofun (fun _ => rfl) (Nat.zero_le _) h
  exact cut_steps_near fair odd hd between hk (by rw [Nat.sub_zero] at le; omega) (seen.trans (Nat.xor_comm _ _)) best
end Ways
end Memory

open Memory in
/-- `memory_curve_least` for the event that the answer is not there or has another bit 0, for every decoder -/
theorem memory_least_other {d s m n : Nat} {p₀ u v : Rat} (H : Ways.Windowed d s (Ways.Least d m n u v p₀) = true) (r a b : Nat)
    (odd : d % 2 = 1) (hd : 3 ≤ d) (hr : 1 ≤ r) (pos : 0 < b) (small : a ≤ b) (top : 0 < p₀) (at_most : (a : Rat) / b ≤ p₀) (D : Nat → Option Nat) :
    (1 - (1 - 2 * Ways.least ((d + 1) / 2) m n u v (a / b)) ^ ((r + 1) / (s + 1))) / 2 ≤ (memory d r a b).expect fun x l => if otherBit l (D x) then 1 else 0 := by
  have proper := memory_proper (r := r) (a := a) odd (by omega) hr pos small
  have least := (memory_curve_least H r a b odd hd hr pos small top at_most fun x => (D x).map (· % 2)).sound
  have same := Circuit.risk_eq proper (fun x => (D x).map (· % 2)) fun _ l c => c ≠ some l
  refine Rat.le_trans least (Rat.le_trans (le_of_same same) ?_)
  rw [Circuit.expect_eq, Circuit.expect_eq]
  refine Cmd.E_mono proper.fair (fun q => ?_) _
  have lt : parities q.frame.m (memory d r a b).observables < 2 := Tables.parities_lt _ (memory d r a b).observables
  generalize parities q.frame.m (memory d r a b).detectors = x
  generalize parities q.frame.m (memory d r a b).observables = l at *
  by_cases h : (D x).map (· % 2) = some l
  · rw [ind_false (not_not_intro h)]; split <;> decide
  · rw [ind_true h, if_pos]; · exact Rat.le_refl
    cases e : D x with
    | none => rfl
    | some c =>
      rw [e] at h
      have h : c % 2 ≠ l := fun h' => h (congrArg some h')
      rw [otherBit, Nat.testBit_zero, Nat.testBit_zero]
      rcases Nat.mod_two_eq_zero_or_one c with c0 | c0 <;> rcases (by omega : l = 0 ∨ l = 1) with rfl | rfl <;> simp_all

open Memory in
/-- **The upper end without the ways that leave the memory**, for every decoder that answers with a lightest set of edges, for weights between the tables. -/
theorem memory_inside_near {W : Weights} {low : List Nat} {x d s : Nat} {E F : Reach} {p₀ : Rat} {as ms : List Rat} (fair : W.Fair low x)
    (H : CountedNear W d (2 * x) E (Curve E.errors ((d + 1) / 2) (((E.den : Rat) / E.num) ^ W.top) p₀ as) = true)
    (H' : CountedNear W d (2 * x) F (fun N _ _ => FewerNear W d s (2 * x) F.errors ms N) = true)
    (r a b : Nat) (odd : d % 2 = 1) (hd : 3 ≤ d) (hr : 1 ≤ r) (pos : 0 < b) (small : a ≤ b) (at_most : (a : Rat) / b ≤ p₀)
    {w : Nat → Nat} (between : Between W low x d r w) {D : Nat → Option Nat} (hD : Lightest (graphOf d r w) D) :
    ((memory d r a b).expect fun x l => if otherBit l (D x) then 1 else 0) ≤ (a / b) ^ ((d + 1) / 2) * ((r + 1) * poly as (a / b) - if s ≤ r then poly ms (a / b) else 0) := by
  have proper := memory_proper (r := r) (a := a) odd (by omega) hr pos small
  refine Rat.le_trans ?_ (lightest_end odd (by omega) hr pos small
    (net_every_near H H' odd hd (ratio_nonneg a b) at_most (fun 𝓕 _ hA => (memory_coupling odd (by omega) hr pos small).cover 𝓕 hA) fun _ he => crossed fair odd hd between he) hD)
  rw [Circuit.expect_eq, Circuit.expect_eq]
  exact Cmd.E_mono proper.fair (fun q => other_ne _ _) _

open Memory in
/-- **A memory of the rotated surface code with the noise SD6: one curve from above for every decoder that answers with a lightest set of edges, for weights between the tables.** -/
theorem memory_curve_near {W : Weights} {low : List Nat} {x d : Nat} {E : Reach} {p₀ : Rat} {as : List Rat} (fair : W.Fair low x)
    (H : CountedNear W d (2 * x) E (Curve E.errors ((d + 1) / 2) (((E.den : Rat) / E.num) ^ W.top) p₀ as) = true)
    (r a b : Nat) (odd : d % 2 = 1) (hd : 3 ≤ d) (hr : 1 ≤ r) (pos : 0 < b) (small : a ≤ b) (at_most : (a : Rat) / b ≤ p₀)
    {w : Nat → Nat} (between : Between W low x d r w) {D : Nat → Option Nat} (hD : Lightest (graphOf d r w) D) :
    ((memory d r a b).expect fun x l => if otherBit l (D x) then 1 else 0) ≤ (r + 1) * ((a / b) ^ ((d + 1) / 2) * poly as (a / b)) := by
  have proper := memory_proper (r := r) (a := a) odd (by omega) hr pos small
  refine Rat.le_trans ?_ (lightest_end odd (by omega) hr pos small
    (near_every fair H odd hd (ratio_nonneg a b) at_most between fun 𝓕 _ hA => (memory_coupling odd (by omega) hr pos small).cover 𝓕 hA) hD)
  rw [Circuit.expect_eq, Circuit.expect_eq]
  exact Cmd.E_mono proper.fair (fun q => other_ne _ _) _

open Memory Memory.Ways in
/-- **The same from below.**  The numbers are those of `memory_meets`, if there is place for the slack of the weights. -/
theorem memory_meets_near {W : Weights} {low : List Nat} {x d s j : Nat} {u v : Rat} (fair : W.Fair low x) (H : Meets W d s j u v = true)
    (place : j + W.stages d 0 d + 2 * x < W.height d d + (d + 1) / 2 * max (W.side + W.side) (W.steep + W.level)) (r a b : Nat) (odd : d % 2 = 1) (hd : 3 ≤ d)
    (hr : s + 1 ≤ r) (pos : 0 < b) (small : 4 * a ≤ b) {w : Nat → Nat} (between : Between W low x d r w) {D : Nat → Option Nat} (hD : Lightest (graphOf d r w) D) :
    calm d r (a / b) * ((a / b) ^ ((d + 1) / 2) * (u * (r + 1) - v)) ≤ (memory d r a b).expect fun x l => if otherBit l (D x) then 1 else 0 := by
  have hr' : 1 ≤ r := Nat.le_trans (Nat.le_add_left 1 s) hr
  let P := Within W d ((d + 1) / 2) j none 0
  refine Rat.le_trans (Meets.sum H hd hr pos small) (Rat.le_trans (sure_outcome odd hr' pos small P) ?_)
  have size : (memory d r a b).detectors.length = (net d r).n := List.length_map _
  have joined : outcome (memory d r a b).den (fun s => ind (Like d r P ((memory d r a b).seen s.m))) (memory d r a b).ops .none =
      (memory d r a b).expect fun x l => ind (Like d r P (2 ^ (net d r).n * l + x)) := by
    show _ = outcome _ _ _ _
    congr 1; funext s
    rw [Circuit.seen, parities_join, size]
    exact congrArg (fun v => ind (Like d r P v)) (Nat.add_comm _ _)
  have proper := memory_proper (r := r) (a := a) odd (by omega) hr' pos (by omega)
  rw [joined, Circuit.expect_eq, Circuit.expect_eq]
  refine Cmd.E_mono proper.fair (fun q => ?_) _
  have zlt : parities q.frame.m (memory d r a b).detectors < 2 ^ (net d r).n := size ▸ Tables.parities_lt _ _
  have llt : parities q.frame.m (memory d r a b).observables < 2 := Tables.parities_lt _ (memory d r a b).observables
  generalize parities q.frame.m (memory d r a b).detectors = z at *
  generalize parities q.frame.m (memory d r a b).observables = l at *
  by_cases like : Like d r P (2 ^ (net d r).n * l + z)
  · rw [ind_true like]
    obtain ⟨c, reach⟩ := like_reaches (W := W) odd (by omega) like
    obtain ⟨T, all, rise, within, e⟩ := like
    rw [Nat.mul_add_mod, Nat.mod_eq_of_lt zlt] at reach
    obtain ⟨y, best, answer⟩ := hD z ⟨c, ((graph_marks w c).1.symm.trans (heavy_marks (W := W) c).1).trans reach⟩
    have other := sure_other_near (r := r) fair odd (by omega) between all rise (within_spare place within) (y := y) (by
      rw [← e, Nat.mul_add_mod, Nat.mod_eq_of_lt zlt]; exact best)
    rw [← e, Nat.mul_add_div (Nat.two_pow_pos _), Nat.div_eq_of_lt zlt, Nat.add_zero] at other
    have one : (graphOf d r w).observables y < 2 := ((graph_marks w y).2.symm.trans (heavy_marks (W := W) y).2) ▸ heavy_one (W := W) (d := d) (r := r) y
    rw [answer, if_pos]; · exact Rat.le_refl
    generalize (graphOf d r w).observables y = c at *
    rw [otherBit]
    rcases (by omega : l = 0 ∨ l = 1) with rfl | rfl <;> rcases (by omega : c = 0 ∨ c = 1) with rfl | rfl <;> simp_all
  · rw [ind_false like]; split <;> decide
end LerProof
