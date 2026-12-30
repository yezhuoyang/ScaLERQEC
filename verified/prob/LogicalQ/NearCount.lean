import LogicalQ.NearWeights
/-!
# The count for a decoder with other weights

`EveryCount` and `EveryNumbers` count the ways from side to side in which the gaps weigh at most as much as the errors.  For a decoder whose weights are only known to be between
two tables, a chain has a slack `c` on its account, and always the same (`bad_listed_between`).  So `n` errors carry `n · top + c` and not `n · top`, and this is the only change:
`CountedNear` is the computation of the kernel, and `sum_near` says what it means for every `p`.
-/
namespace LerProof
open DecoderProof

/-- The lists of two graphs are the same if both have the same places, steps and gaps. -/
theorem Ways.starts_same {N N' : Net} {α : Type} (S : Ways N α) (S' : Ways N' α) (board : S.board = S'.board) (row : S.row = S'.row) (steps : S.steps = S'.steps)
    (first : S.first = S'.first) (gap : S.gap = S'.gap) (near : S.near = S'.near) (far : S.far = S'.far) (n : Nat) : S.starts n = S'.starts n := by
  have legs : ∀ n, S.legs n = S'.legs n := fun n => by
    induction n with
    | zero => funext o; cases o <;> simp only [Ways.legs]
    | succ n ih => funext o; cases o <;> simp only [Ways.legs, far, board, steps, gap, ih]
  simp only [Ways.starts, legs, row, steps, first, near]

namespace Memory
variable {W : Weights} {low : List Nat} {d r x c T : Nat}

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

/-! ## The two tables -/

/-- The same weights with other numbers for the steps that are not at a side -/
abbrev Weights.under (W : Weights) (low : List Nat) : Weights := { W with mid := low }

/-- **What an edge weighs at least**: `low` for a step that is not at a side, and `side - x` at a side. -/
def Weights.least (W : Weights) (low : List Nat) (x d : Nat) (e : Point × Point) : Nat :=
  if e.1.1 = 0 ∨ e.2.1 = d then W.side - x else (W.under low).weight d e

/-- **What an edge weighs at most**: as in `W`, and `side + x` at a side. -/
def Weights.most (W : Weights) (x d : Nat) (e : Point × Point) : Nat := if e.1.1 = 0 ∨ e.2.1 = d then W.side + x else W.weight d e

/-- The edge is at a side. -/
def atSide (d r i : Nat) : Bool := decide (((steps d r).getD i default).1.1 = 0 ∨ ((steps d r).getD i default).2.1 = d)

/-- **The weights `w` of the edges are between the two tables**, up to one factor. -/
def Between (W : Weights) (low : List Nat) (x d r : Nat) (w : Nat → Nat) : Prop :=
  (net d r).Between (fun i => W.least low x d ((steps d r).getD i default)) (fun i => W.most x d ((steps d r).getD i default)) w

/-- The numbers of both tables make sense. -/
def Weights.Fair (W : Weights) (low : List Nat) (x : Nat) : Prop := W.Good ∧ (W.under low).Good ∧ x < W.side
instance : Decidable (W.Fair low x) := by unfold Weights.Fair; infer_instance

/-! ## The lists of errors -/

/-- **The errors `e` contain a chain from side to side** in which the gaps and what the errors leave over are together at most `top` for each error and `c`. -/
def Crossed (W : Weights) (d r c : Nat) (e : Choice) : Prop := ∃ (good : W.Good) (odd : d % 2 = 1) (hd : 3 ≤ d), ∃ l ∈ (sides W d r good odd hd).starts (heavy W d r).m,
  l.1 ≠ [] ∧ l.2 + nsum l.1 (spare W d r) ≤ l.1.length * W.top + c ∧ l.1.Nodup ∧ ∀ i ∈ l.1, e i = true

/-- **If a decoder with weights between the tables misses, there is such a chain.** -/
theorem crossed (fair : W.Fair low x) (odd : d % 2 = 1) (hd : 3 ≤ d) {w : Nat → Nat} (between : Between W low x d r w) {e : Choice}
    (he : Net.Bad { net d r with w := w } 0 e) : Crossed W d r (2 * x) e := by
  obtain ⟨good, good', small⟩ := fair
  refine ⟨good, odd, hd, ?_⟩
  rw [Ways.starts_same (sides W d r good odd hd) (sides (W.under low) d r good' odd hd) rfl rfl rfl rfl rfl rfl rfl]
  refine (sides (W.under low) d r good' odd hd).bad_listed_between (side := atSide d r) (heavy_ok good' odd (by omega)) between (fun i hi => ?_) (fun i hi side => ?_)
    (fun i _ => ?_) (fun i _ => ?_) he
  · have pos := (heavy_ok (r := r) good' odd (by omega)).pos i hi
    show 0 < Weights.least W low x d _
    unfold Weights.least; split
    · omega
    · exact pos
  · obtain ⟨e, he, rfl⟩ := edge_step (d := d) (r := r) hi
    obtain ⟨-, -, h₃, -, -, -, h₇, -⟩ := ends_cases (r := r) odd (by omega) he
    rw [atSide, decide_eq_true_eq, steps_index he] at side
    show (net d r).u _ = (net d r).near ∨ (net d r).v _ = (net d r).near ∨ (net d r).u _ = (net d r).far ∨ (net d r).v _ = (net d r).far
    rw [net_u he, net_v he]
    rcases side with s | s
    · exact .inl (h₃.2 s)
    · exact .inr (.inr (.inr (h₇.2 s)))
  · show Weights.weight (W.under low) d ((steps d r).getD i default) ≤ Weights.least W low x d ((steps d r).getD i default) + _
    generalize h : (steps d r).getD i default = e
    unfold Weights.least atSide
    rw [h]
    by_cases s : e.1.1 = 0 ∨ e.2.1 = d
    · rw [if_pos s, if_pos (decide_eq_true s), Weights.weight, if_pos s]; show W.side ≤ _; omega
    · rw [if_neg s]; exact Nat.le_add_right _ _
  · show W.top - W.weight d ((steps d r).getD i default) + Weights.most W x d ((steps d r).getD i default) ≤ _
    generalize h : (steps d r).getD i default = e
    have top : W.weight d e ≤ W.top := weight_le e
    unfold Weights.most atSide
    rw [h]
    by_cases s : e.1.1 = 0 ∨ e.2.1 = d
    · rw [if_pos s, if_pos (decide_eq_true s)]; rw [Weights.weight, if_pos s] at top ⊢; omega
    · rw [if_neg s]; omega

/-- **The upper end as a sum over lists of errors**, as in `net_lists`. -/
theorem net_lists_near (good : W.Good) (odd : d % 2 = 1) (hd : 3 ≤ d) {p : Rat} (p₀ : 0 ≤ p)
    {Pr : (Choice → Prop) → Rat} (cover : ∀ (𝓕 : List (List Nat)) {A : Choice → Prop},
      (∀ e, A e → ∃ F ∈ 𝓕, F.Nodup ∧ ∀ i ∈ F, e i = true) → Pr A ≤ rsum 𝓕 (wgt fun i => p * price d r i)) {A : Choice → Prop} (all : ∀ e, A e → Crossed W d r c e) :
    ∃ K, Pr A ≤ rsum (List.range K) fun n => (p / 15) ^ (n + 1) *
      rsum ((sides W d r good odd hd).starts (heavy W d r).m) (carries W d r (upto (((n + 1) * W.top + c))) (n + 1) 0) := by
  let S := sides W d r good odd hd
  let l := S.starts (heavy W d r).m
  let fine (w : List Nat × Nat) : Bool := decide (w.1 ≠ [] ∧ w.2 + nsum w.1 (spare W d r) ≤ w.1.length * W.top + c)
  obtain ⟨K, hK⟩ : ∃ K, ∀ w ∈ l, w.1.length ≤ K := by
    induction l with
    | nil => exact ⟨0, nofun⟩
    | cons w l ih =>
      obtain ⟨K, h⟩ := ih
      exact ⟨K + w.1.length, fun w' hw => by
        rcases List.mem_cons.1 hw with rfl | hw
        · omega
        · have := h w' hw; omega⟩
  have q₀ : 0 ≤ p / 15 := by rw [Rat.div_def]; exact Rat.mul_nonneg p₀ (by decide +kernel)
  have scaled : ∀ F, wgt (fun i => p * price d r i) F = (p / 15) ^ F.length * wgt (units d r) F := fun F => by
    rw [← wgt_scaled]; congr 1; funext i; rw [units, Rat.div_def]; grind
  let term (w : List Nat × Nat) (n : Nat) : Rat := (p / 15) ^ (n + 1) * carries W d r (upto (((n + 1) * W.top + c))) (n + 1) 0 w
  have term₀ : ∀ w n, 0 ≤ term w n := fun w n => Rat.mul_nonneg (Rat.pow_nonneg q₀) (carries_nonneg (upto_nonneg _) ..)
  refine ⟨K, Rat.le_trans (cover ((l.filter fine).map (·.1)) fun e he => ?_) ?_⟩
  · obtain ⟨_, _, _, w, hw, some_error, h, nodup, all⟩ := all e he
    exact ⟨w.1, List.mem_map.2 ⟨w, List.mem_filter.2 ⟨hw, decide_eq_true ⟨some_error, h⟩⟩, rfl⟩, nodup, all⟩
  · rw [rsum_map]
    refine Rat.le_trans (b := rsum l fun w => rsum (List.range K) (term w)) ?_ ?_
    · clear_value l
      induction l with
      | nil => exact Rat.le_refl
      | cons w l ih =>
        have := ih fun w' hw => hK w' (List.mem_cons_of_mem _ hw)
        have pos : 0 ≤ rsum (List.range K) (term w) := rsum_nonneg fun n _ => term₀ w n
        rw [List.filter_cons, rsum_cons]
        split
        · next c' =>
          obtain ⟨some_error, h⟩ := of_decide_eq_true c'
          have len : w.1.length = w.1.length - 1 + 1 := by
            have := List.length_pos_iff.2 some_error; omega
          have mem : w.1.length - 1 ∈ List.range K := List.mem_range.2 (by have := hK w List.mem_cons_self; omega)
          obtain ⟨a, b, e⟩ := List.append_of_mem mem
          have rest : ∀ l : List Nat, 0 ≤ rsum l (term w) := fun l => rsum_nonneg fun n _ => term₀ w n
          have one : wgt (fun i => p * price d r i) w.1 = term w (w.1.length - 1) := by
            simp only [term, carries]
            rw [if_pos len, upto, if_pos (by rw [← len, Nat.zero_add]; exact h), Rat.mul_one, scaled, ← len]
          have := rest a; have := rest b
          rw [rsum_cons, e, rsum_append, rsum_cons, one]
          grind
        · grind
    · rw [rsum_comm]
      exact le_of_same (rsum_congr fun n _ => rsum_mul ..)

/-- **The upper end as a count**, for every odd distance and every number of rounds, as in `net_ways`. -/
theorem net_ways_near (good : W.Good) (odd : d % 2 = 1) (hd : 3 ≤ d) {p : Rat} (p₀ : 0 ≤ p)
    {Pr : (Choice → Prop) → Rat} (cover : ∀ (𝓕 : List (List Nat)) {A : Choice → Prop},
      (∀ e, A e → ∃ F ∈ 𝓕, F.Nodup ∧ ∀ i ∈ F, e i = true) → Pr A ≤ rsum 𝓕 (wgt fun i => p * price d r i)) {A : Choice → Prop} (all : ∀ e, A e → Crossed W d r c e) :
    ∃ K, Pr A ≤ (r + 1) * rsum (List.range K) fun n => (p / 15) ^ (n + 1) * crossing W d (d + r) (upto (((n + 1) * W.top + c))) n := by
  obtain ⟨K, h⟩ := net_lists_near (r := r) good odd hd p₀ cover all
  have q₀ : 0 ≤ p / 15 := by rw [Rat.div_def]; exact Rat.mul_nonneg p₀ (by decide +kernel)
  refine ⟨K, Rat.le_trans h ?_⟩
  rw [← rsum_mul]
  refine rsum_le fun n _ => ?_
  have := Rat.mul_le_mul_of_nonneg_left (starts_ride (r := r) (upto_nonneg (((n + 1) * W.top + c))) good odd hd (Nat.le_refl _) n (heavy W d r).m)
    (Rat.pow_nonneg (n := n + 1) q₀)
  refine Rat.le_trans this (le_of_same ?_)
  grind

/-! ## The sum over all numbers of errors -/

/-- `sum_fades` for any load `l n` of `n + 1` errors. -/
theorem sum_fades_near {k M b : Nat} {l : Nat → Nat} (few : k ≤ M + 1) {count : Nat → Rat} {p₀ c x rate start : Rat}
    (rate₀ : 0 ≤ rate) (H : ∀ n J, crossing W d J (upto (l n)) n ≤ x ^ ((n + 1) * b) * (rate ^ n * start)) (start₀ : 0 ≤ start) (x₀ : 0 ≤ x)
    (limit : ∀ n < M, ∀ J, crossing W d J (upto (l n)) n ≤ count n) (none : ∀ n, n + 1 < k → count n = 0) (pos : 0 < p₀)
    (fade : p₀ / 15 * x ^ b * rate < 1)
    (sum : rsum (List.range M) (fun n => (p₀ / 15) ^ (n + 1) * count n) +
      p₀ / 15 * x ^ b * start * ((p₀ / 15 * x ^ b * rate) ^ M * (1 - p₀ / 15 * x ^ b * rate)⁻¹) ≤ c)
    {p : Rat} (p₁ : 0 ≤ p) (p₂ : p ≤ p₀) {way : Nat → Rat} (way₀ : ∀ n, 0 ≤ way n)
    (way_le : ∀ n, ∃ J, way n ≤ crossing W d J (upto (l n)) n) (K : Nat) :
    rsum (List.range K) (fun n => (p / 15) ^ (n + 1) * way n) ≤ c * (p / p₀) ^ k := by
  let t := p / p₀
  have ne : p₀ ≠ 0 := Rat.ne_of_gt pos
  have inv₀ : 0 ≤ p₀⁻¹ := Rat.le_of_lt (Rat.inv_pos.2 pos)
  have t₀ : 0 ≤ t := by show 0 ≤ p / p₀; rw [Rat.div_def]; exact Rat.mul_nonneg p₁ inv₀
  have t₁ : t ≤ 1 := by
    show p / p₀ ≤ 1
    rw [Rat.div_def, ← Rat.mul_inv_cancel _ ne]; exact Rat.mul_le_mul_of_nonneg_right p₂ inv₀
  have p_eq : p / 15 = p₀ / 15 * t := by show _ = p₀ / 15 * (p / p₀); grind
  have q₀ : 0 ≤ p₀ / 15 := by rw [Rat.div_def]; exact Rat.mul_nonneg (Rat.le_of_lt pos) (by decide +kernel)
  have T₀ : 0 ≤ t ^ k := Rat.pow_nonneg t₀
  let a := p₀ / 15 * x ^ b
  have a₀ : 0 ≤ a := Rat.mul_nonneg q₀ (Rat.pow_nonneg x₀)
  let term (n : Nat) : Rat := (p / 15) ^ (n + 1) * way n
  have term₀ : ∀ n, 0 ≤ term n := fun n => Rat.mul_nonneg (Rat.pow_nonneg (by rw [p_eq]; exact Rat.mul_nonneg q₀ t₀)) (way₀ n)
  have first : ∀ n ∈ List.range M, term n ≤ t ^ k * ((p₀ / 15) ^ (n + 1) * count n) := fun n hn => by
    obtain ⟨J, hJ⟩ := way_le n
    have le := Rat.le_trans hJ (limit n (List.mem_range.1 hn) J)
    have w₀ : 0 ≤ (p₀ / 15) ^ (n + 1) := Rat.pow_nonneg q₀
    simp only [term]
    rw [p_eq, mul_pow]
    by_cases h : n + 1 < k
    · rw [none n h] at le ⊢
      have := Rat.mul_le_mul_of_nonneg_left le (Rat.mul_nonneg w₀ (Rat.pow_nonneg (n := n + 1) t₀))
      grind
    · have c₀ : 0 ≤ count n := Rat.le_trans (way₀ n) le
      have h₁ := Rat.mul_le_mul_of_nonneg_left le (Rat.mul_nonneg w₀ (Rat.pow_nonneg (n := n + 1) t₀))
      have h₂ := Rat.mul_le_mul_of_nonneg_left (pow_split t₀ t₁ (show k ≤ n + 1 by omega)) (Rat.mul_nonneg w₀ c₀)
      grind
  have second : ∀ i, term (M + i) ≤ t ^ k * (a * start) * (a * rate) ^ (M + i) := fun i => by
    obtain ⟨J, hJ⟩ := way_le (M + i)
    have h := Rat.le_trans hJ (H (M + i) J)
    have w₀ : 0 ≤ (p₀ / 15) ^ (M + i + 1) := Rat.pow_nonneg q₀
    simp only [term]
    rw [p_eq, mul_pow]
    have big₀ : 0 ≤ x ^ ((M + i + 1) * b) * (rate ^ (M + i) * start) :=
      Rat.mul_nonneg (Rat.pow_nonneg x₀) (Rat.mul_nonneg (Rat.pow_nonneg rate₀) start₀)
    have h₁ := Rat.mul_le_mul_of_nonneg_left h (Rat.mul_nonneg w₀ (Rat.pow_nonneg (n := M + i + 1) t₀))
    have h₂ := Rat.mul_le_mul_of_nonneg_left (pow_split t₀ t₁ (show k ≤ M + i + 1 by omega)) (Rat.mul_nonneg w₀ big₀)
    have e : (p₀ / 15) ^ (M + i + 1) * (x ^ ((M + i + 1) * b) * (rate ^ (M + i) * start)) = a * start * (a * rate) ^ (M + i) := by
      rw [pow_times, mul_pow a rate, Rat.pow_succ, Rat.pow_succ,
        show a ^ (M + i) = (p₀ / 15) ^ (M + i) * (x ^ b) ^ (M + i) from mul_pow ..]
      show _ = p₀ / 15 * x ^ b * start * _; grind
    refine Rat.le_trans h₁ (Rat.le_trans (le_of_same ?_) (Rat.le_trans h₂ (le_of_same ?_)))
    · grind
    · rw [e]; grind
  have cut : rsum (List.range K) term ≤ rsum (List.range M) term + rsum (List.range K) fun i => term (M + i) := by
    have : rsum (List.range K) term ≤ rsum (List.range (M + K)) term := rsum_le_range List.nodup_range
      (fun a ha => by have := List.mem_range.1 ha; omega) fun n _ => term₀ n
    rwa [List.range_add, rsum_append, rsum_map] at this
  have head := rsum_le first
  have tail := rsum_le fun i (_ : i ∈ List.range K) => second i
  rw [rsum_mul] at head tail
  have more := Rat.mul_le_mul_of_nonneg_left (geometric (Rat.mul_nonneg a₀ rate₀) fade M K) (Rat.mul_nonneg T₀ (Rat.mul_nonneg a₀ start₀))
  have whole := Rat.mul_le_mul_of_nonneg_left sum T₀
  have total : rsum (List.range K) term ≤ t ^ k * c := by
    refine Rat.le_trans cut (Rat.le_trans (add_le head (Rat.le_trans tail more)) (Rat.le_trans (le_of_same ?_) whole))
    show _ + _ * (a * start) * ((a * rate) ^ M * (1 - a * rate)⁻¹) = _ * (_ + a * start * ((a * rate) ^ M * (1 - a * rate)⁻¹))
    grind
  exact Rat.le_trans total (le_of_same (Rat.mul_comm ..))

/-! ## What the kernel computes -/

private theorem each_self (l : List Nat) {γ : Type} (k : List Nat → γ) : each (fun a k => force a k) l k = k l := by
  rw [each_eq (g := fun a => a) (fun _ _ => force_eq _ _), List.map_id']

private theorem again_eq (s : Nat) {γ : Type} (u v : Nat → Nat) (V : List Nat) (k : List Nat → List Nat → γ) :
    again s (linksOf W d u) (hopsOf W d T u v) V k = k ((checks d).map fun Q => nsum (errors W d Q) fun e => e.1 * u e.2.1 * nth (slot d e.2.2) (s :: V))
      ((checks d).map fun P => nsum (checks d) fun Q => hop W T u v P Q * nsum (errors W d Q) fun e => e.1 * u e.2.1 * nth (slot d e.2.2) (s :: V)) := by
  rw [again, each_eq (g := fun l => gather (s :: V) l 0) fun a k => force_eq .., each_eq (g := fun row => dot row _ 0) fun a k => force_eq ..]
  simp only [linksOf, hopsOf, List.map_map, Function.comp_def, gather_map, dot_map, Nat.add_zero]

private theorem settle_some (s : Nat) (L : List (List (Nat × Nat))) (K : List (List Nat)) (far : List Nat) {γ : Type} (n : Nat) :
    ∀ V, ∃ V', ∀ k : List Nat → γ, settle s L K far n V k = k V' := by
  have two (c : Nat) (F : List Nat) : ∀ U : List Nat, ∃ V', ∀ k : List Nat → γ, (F.rec (fun _ k => k [])
      (fun f _ more U k => List.rec (k []) (fun u U _ => force (larger u (f / c + 1)) fun v => more U fun l => k (v :: l)) U) : List Nat → (List Nat → γ) → γ) U k = k V' := by
    induction F with
    | nil => exact fun _ => ⟨[], fun _ => rfl⟩
    | cons f F ih =>
      intro U
      cases U with
      | nil => exact ⟨[], fun _ => rfl⟩
      | cons u U =>
        obtain ⟨V', h⟩ := ih U
        exact ⟨larger u (f / c + 1) :: V', fun k => (force_eq ..).trans (h _)⟩
  induction n with
  | zero => exact fun V => ⟨V, fun _ => rfl⟩
  | succ n ih =>
    intro V
    let F := K.map fun row => dot row (L.map fun l => gather (s :: V) l 0) 0
    obtain ⟨V₁, h₁⟩ := two (s * s * most (s * s) F V) F far
    obtain ⟨V₂, h₂⟩ := ih V₁
    refine ⟨V₂, fun k => ?_⟩
    rw [settle, again, each_eq (g := fun l => gather (s :: V) l 0) fun a k => force_eq .., each_eq (g := fun row => dot row _ 0) fun a k => force_eq .., force_eq]
    exact (h₁ _).trans (h₂ k)

private theorem atMost_ge {s : Nat} (s₀ : 0 < s) {E : Reach} (num₀ : 0 < E.num) {top rate start n : Nat} :
    ((E.den : Rat) / E.num) ^ ((n + 1) * top) * ((rate : Rat) ^ n * (start * ((s : Rat)⁻¹ * ((s : Rat)⁻¹ * (s : Rat)⁻¹)))) ≤
      (atMost s E top rate start n : Nat) := by
  unfold atMost
  generalize (n + 1) * top = m
  have pos : 0 < E.num ^ m * (s * (s * s)) := Nat.mul_pos (Nat.pow_pos num₀) (Nat.mul_pos s₀ (Nat.mul_pos s₀ s₀))
  have pos' : (0 : Rat) < (E.num ^ m * (s * (s * s)) : Nat) := by exact_mod_cast pos
  have s' : (s : Rat) ≠ 0 := Rat.ne_of_gt (by exact_mod_cast s₀)
  have num' : (E.num : Rat) ≠ 0 := Rat.ne_of_gt (by exact_mod_cast num₀)
  have lt := Nat.lt_mul_div_succ (E.den ^ m * (rate ^ n * start)) pos
  refine Rat.le_of_mul_le_mul_right ?_ pos'
  refine Rat.le_trans (le_of_same ?_) (Rat.le_trans (Rat.natCast_le_natCast.2 (Nat.le_of_lt lt)) (le_of_same ?_))
  · have power : ((E.den : Rat) / E.num) ^ m * (E.num : Rat) ^ m = (E.den : Rat) ^ m := by
      rw [← mul_pow]; congr 1; grind
    simp only [Rat.natCast_mul, Rat.natCast_pow]
    rw [← power]
    have : (s : Rat)⁻¹ * s = 1 := Rat.inv_mul_cancel _ s'
    generalize (s : Rat)⁻¹ = t at this
    generalize ((E.den : Rat) / E.num) ^ m = u
    rw [show u * ((rate : Rat) ^ n * (start * (t * (t * t)))) * ((E.num : Rat) ^ m * (s * (s * s))) =
      u * (E.num : Rat) ^ m * ((rate : Rat) ^ n * start) * ((t * s) * ((t * s) * (t * s))) by grind, this]
    grind
  · rw [Rat.natCast_mul, Rat.mul_comm]

/-- A limit for the start with the slack: `start · (den / num) ^ c`, rounded up -/
def raised (E : Reach) (c start : Nat) : Nat := start * E.den ^ c / E.num ^ c + 1

/-- The slack is a factor of the start. -/
private theorem raised_ge {E : Reach} (num₀ : 0 < E.num) (c start : Nat) : ((E.den : Rat) / E.num) ^ c * start ≤ (raised E c start : Nat) := by
  have pos : 0 < E.num ^ c := Nat.pow_pos num₀
  have pos' : (0 : Rat) < (E.num ^ c : Nat) := by exact_mod_cast pos
  have num' : (E.num : Rat) ≠ 0 := Rat.ne_of_gt (by exact_mod_cast num₀)
  have lt := Nat.lt_mul_div_succ (start * E.den ^ c) pos
  refine Rat.le_of_mul_le_mul_right ?_ pos'
  refine Rat.le_trans (le_of_same ?_) (Rat.le_trans (Rat.natCast_le_natCast.2 (Nat.le_of_lt lt)) (le_of_same ?_))
  · have power : ((E.den : Rat) / E.num) ^ c * (E.num : Rat) ^ c = (E.den : Rat) ^ c := by
      rw [← mul_pow]; congr 1; grind
    simp only [Rat.natCast_mul, Rat.natCast_pow]
    rw [← power]; grind
  · rw [Rat.natCast_mul, Rat.mul_comm]; rfl

/-- **The ways with `n + 1` errors are not more than a power**, with the slack in the start. -/
theorem crossing_near {E : Reach} {rate start : Nat} {V : Check → Rat} (odd : d % 2 = 1) (hd : 3 ≤ d) (num₀ : 0 < E.num) (le : E.num ≤ E.den)
    (fades : Fades W d ((E.num : Rat) / E.den) rate (start * ((grain : Rat)⁻¹ * ((grain : Rat)⁻¹ * (grain : Rat)⁻¹))) V) (n J : Nat) :
    crossing W d J (upto ((n + 1) * W.top + c)) n ≤
      ((E.den : Rat) / E.num) ^ ((n + 1) * W.top) * ((rate : Rat) ^ n * ((raised E c start : Nat) * ((grain : Rat)⁻¹ * ((grain : Rat)⁻¹ * (grain : Rat)⁻¹)))) := by
  have num' : (0 : Rat) < E.num := by exact_mod_cast num₀
  have den' : (0 : Rat) < E.den := by exact_mod_cast Nat.lt_of_lt_of_le num₀ le
  have x₀ : (0 : Rat) ≤ E.den / E.num := by rw [Rat.div_def]; exact Rat.mul_nonneg (Rat.le_of_lt den') (Rat.le_of_lt (Rat.inv_pos.2 num'))
  have y₁ : (E.num : Rat) / E.den ≤ 1 := by
    rw [Rat.div_def, ← Rat.mul_inv_cancel _ (Rat.ne_of_gt den')]
    exact Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 le) (Rat.le_of_lt (Rat.inv_pos.2 den'))
  have xy : (E.den : Rat) / E.num * (E.num / E.den) = 1 := by have := Rat.ne_of_gt num'; have := Rat.ne_of_gt den'; grind
  refine Rat.le_trans (crossing_upto fades odd (by omega) x₀ y₁ xy J n ((n + 1) * W.top + c)) ?_
  have g₀ : 0 ≤ (grain : Rat)⁻¹ * ((grain : Rat)⁻¹ * (grain : Rat)⁻¹) := by decide +kernel
  have power : ((E.den : Rat) / E.num) ^ ((n + 1) * W.top + c) = ((E.den : Rat) / E.num) ^ ((n + 1) * W.top) * ((E.den : Rat) / E.num) ^ c := pow_add ..
  rw [power]
  have a₀ : 0 ≤ ((E.den : Rat) / E.num) ^ ((n + 1) * W.top) * ((rate : Rat) ^ n * ((grain : Rat)⁻¹ * ((grain : Rat)⁻¹ * (grain : Rat)⁻¹))) :=
    Rat.mul_nonneg (Rat.pow_nonneg x₀) (Rat.mul_nonneg (Rat.pow_nonneg Rat.natCast_nonneg) g₀)
  have := Rat.mul_le_mul_of_nonneg_left (raised_ge num₀ c start) a₀
  grind

variable (W d c) in
/-- `Counted`, with the slack `c` for each chain -/
noncomputable def CountedNear (E : Reach) (k : List Nat → Nat → Nat → Bool) : Bool :=
  force E.errors fun M => force grain fun s => force W.top fun top => force ((M * top + c) / W.time) fun T => force E.layers fun U =>
  force (2 * s * (E.num ^ W.time) ^ (U + 1) / ((E.den ^ W.time) ^ U * (E.den ^ W.time - E.num ^ W.time)) + 1) fun R =>
  decide (W.Good ∧ (d + 1) / 2 ≤ M + 1 ∧ M * top + c < W.time * (T + 1) ∧ 0 < E.num ∧ E.num ≤ E.den ∧
    ((E.num : Rat) / E.den) ^ W.time < 1 ∧
    2 * ((((E.num : Rat) / E.den) ^ W.time) ^ (U + 1) * (1 - ((E.num : Rat) / E.den) ^ W.time)⁻¹) * s ≤ R) &&
  table W d U fun G =>
  links W d (fun g => fine s E.num E.den g) (fun x => x + R) G fun L K N near far =>
  settle s L K far E.turns ((checks d).map fun _ => s * E.high) fun V => again s L K V fun out come =>
  force (most (s * s) come V) fun rate => force (dot near out (s * gather (s :: V) N 0)) fun start => force (raised E c start) fun start =>
  pass (s * s * rate) come V far &&
  force (room (Nat.log2 (atMost s E top rate start (M - 1)) + 1)) fun Z =>
  ((List.range M).all fun n => Nat.blt (atMost s E top rate start n + 1) Z) &&
  force (Z ^ (M * top + c + 1)) fun B => table W d T fun G => each (fun a k => force a k) (numbers W d M Z B G) fun A =>
  each (fun n k => force (nth n A % Z ^ ((n + 1) * top + c + 1) % (Z - 1)) k) (List.range M) fun N =>
  ((List.range ((d + 1) / 2 - 1)).all fun n => Nat.beq (nth n N) 0) && k N rate start

/-- **The numbers that the kernel reads off are the ways**, if `Z` is large enough for them. -/
theorem read_ways_near {E : Reach} {T rate start Z : Nat} {V : Check → Rat} (odd : d % 2 = 1) (hd : 3 ≤ d) (num₀ : 0 < E.num) (le : E.num ≤ E.den)
    (fades : Fades W d ((E.num : Rat) / E.den) rate (start * ((grain : Rat)⁻¹ * ((grain : Rat)⁻¹ * (grain : Rat)⁻¹))) V)
    (few : ∀ n ∈ List.range E.errors, Nat.blt (atMost grain E W.top rate (raised E c start) n + 1) Z = true) {n : Nat} (hn : n < E.errors) :
    nth n ((List.range E.errors).map fun n => nth n (numbers W d E.errors Z (Z ^ (E.errors * W.top + c + 1)) (tableOf W d T)) % Z ^ ((n + 1) * W.top + c + 1) % (Z - 1)) =
      ways W d T (fun g => if g ≤ (n + 1) * W.top + c then 1 else 0) n := by
  have cast : ((ways W d T (fun g => if g ≤ (n + 1) * W.top + c then 1 else 0) n : Nat) : Rat) = crossing W d T (upto ((n + 1) * W.top + c)) n := by
    rw [ways_cast]; congr 1; funext g; unfold upto; split <;> rfl
  have small : ways W d T (fun g => if g ≤ (n + 1) * W.top + c then 1 else 0) n + 1 < Z := by
    have few := few n (List.mem_range.2 hn)
    rw [Nat.blt_eq] at few
    refine Nat.lt_of_le_of_lt (Nat.add_le_add_right (Rat.natCast_le_natCast.1 ?_) 1) few
    rw [cast]
    exact Rat.le_trans (crossing_near odd hd num₀ le fades n T) (atMost_ge (by decide) num₀)
  rw [nth_map _ _ hn]
  exact (ways_numbers odd (by omega) hn (Nat.add_le_add_right (Nat.mul_le_mul_right _ hn) _) small).symm

/-- **What the numbers mean** that `CountedNear` gives on: `N` are the ways, however many layers a gap may have, and `rate` and `start` are for more errors. -/
theorem CountedNear.numbers {E : Reach} {k : List Nat → Nat → Nat → Bool} (H : CountedNear W d c E k = true) (odd : d % 2 = 1) (hd : 3 ≤ d) :
    ∃ (N : List Nat) (rate start T : Nat), k N rate start = true ∧ W.Good ∧ (d + 1) / 2 ≤ E.errors + 1 ∧ (0 < E.num ∧ E.num ≤ E.den) ∧
      (∀ n J, crossing W d J (upto ((n + 1) * W.top + c)) n ≤ ((E.den : Rat) / E.num) ^ ((n + 1) * W.top) * ((rate : Rat) ^ n * (start * ((grain : Rat)⁻¹ * ((grain : Rat)⁻¹ * (grain : Rat)⁻¹))))) ∧
      (∀ n < (d + 1) / 2 - 1, nth n N = 0) ∧
      ∀ n < E.errors, (∀ J, crossing W d J (upto ((n + 1) * W.top + c)) n ≤ (nth n N : Nat)) ∧ ((nth n N : Nat) : Rat) = crossing W d T (upto ((n + 1) * W.top + c)) n := by
  rw [CountedNear, force_eq, force_eq, force_eq, force_eq, force_eq, force_eq, table_eq, links_eq, Bool.and_eq_true, decide_eq_true_eq] at H
  obtain ⟨⟨good, long, wide, num₀, le, Y₁, rest⟩, H⟩ := H
  generalize (E.errors * W.top + c) / W.time = T at wide H
  generalize 2 * grain * (E.num ^ W.time) ^ (E.layers + 1) / ((E.den ^ W.time) ^ E.layers * (E.den ^ W.time - E.num ^ W.time)) + 1 = R at rest H
  obtain ⟨V, settled⟩ := settle_some (γ := Bool) grain (linksOf W d (fine grain E.num E.den)) (hopsOf W d E.layers (fine grain E.num E.den) (· + R))
    (farsOf W d (fine grain E.num E.den)) E.turns ((checks d).map fun _ => grain * E.high)
  rw [settled] at H; clear settled
  rw [again_eq, force_eq, force_eq, force_eq] at H
  generalize most _ _ _ = rate at H
  rw [Bool.and_eq_true, force_eq, force_eq, table_eq, each_self, each_eq (g := fun n => nth n _ % _ % _) fun _ _ => force_eq ..,
    Bool.and_eq_true, Bool.and_eq_true, List.all_eq_true, List.all_eq_true] at H
  obtain ⟨check, few, zero, last⟩ := H
  have fades := fades_listed (W := W) (d := d) (T := E.layers) (by decide) (Nat.lt_of_lt_of_le num₀ le) le Y₁ rest (pass_spec check)
  have start_eq : dot (endsOf W d fun g => fine grain E.num E.den g) ((checks d).map fun Q =>
      nsum (errors W d Q) fun e => e.1 * fine grain E.num E.den e.2.1 * nth (slot d e.2.2) (grain :: V))
      (grain * gather (grain :: V) (nearOf W d fun g => fine grain E.num E.den g) 0) = begins W d grain E.num E.den V := by
    simp only [endsOf, nearOf, gather_map, dot_map, Nat.add_zero]; rfl
  rw [start_eq] at few last zero
  generalize room _ = Z at few last zero
  have value : ∀ n < E.errors, ((nth n ((List.range E.errors).map fun n => nth n (Memory.numbers W d E.errors Z (Z ^ (E.errors * W.top + c + 1)) (tableOf W d T)) %
      Z ^ ((n + 1) * W.top + c + 1) % (Z - 1)) : Nat) : Rat) = crossing W d T (upto ((n + 1) * W.top + c)) n := fun n hn => by
    rw [read_ways_near odd hd num₀ le fades few hn, ways_cast]; congr 1; funext g; unfold upto; split <;> rfl
  refine ⟨_, _, _, T, last, good, long, ⟨num₀, le⟩, fun n J => crossing_near odd hd num₀ le fades n J, fun n hn => Nat.eq_of_beq_eq_true (zero n (List.mem_range.2 hn)), fun n hn => ⟨fun J => ?_, value n hn⟩⟩
  rw [value n hn]
  exact crossing_cut (upto_nonneg _) (fun g hg => if_neg (Nat.not_le.2 hg)) (Nat.lt_of_le_of_lt (Nat.add_le_add_right (Nat.mul_le_mul_right _ hn) _) wide) n

/-- **From the kernel's answer to one curve**: the sum over all numbers of errors is at most `p ^ h · (a₀ + a₁ p + …)`, for every `p ≤ p₀`. -/
theorem sum_near {E : Reach} {p₀ : Rat} {as : List Rat} (H : CountedNear W d c E (Curve E.errors ((d + 1) / 2) (((E.den : Rat) / E.num) ^ W.top) p₀ as) = true)
    (odd : d % 2 = 1) (hd : 3 ≤ d) {p : Rat} (pos : 0 < p) (small : p ≤ p₀) {way : Nat → Rat} (way₀ : ∀ n, 0 ≤ way n)
    (way_le : ∀ n, ∃ J, way n ≤ crossing W d J (upto ((n + 1) * W.top + c)) n) (K : Nat) :
    rsum (List.range K) (fun n => (p / 15) ^ (n + 1) * way n) ≤ p ^ ((d + 1) / 2) * poly as p := by
  obtain ⟨N, rate, start, T, h, -, long, ⟨num₀, le⟩, fades, none, all⟩ := CountedNear.numbers H odd hd
  rw [Curve, Bool.and_eq_true, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨p₀pos, one, -, fade⟩, -⟩, under⟩ := h
  have x₀ : (0 : Rat) ≤ (E.den : Rat) / E.num := ratio_nonneg E.den E.num
  have X₀ : (0 : Rat) ≤ ((E.den : Rat) / E.num) ^ W.top := Rat.pow_nonneg x₀
  have rate₀ : (0 : Rat) ≤ rate := Rat.natCast_nonneg
  have start₀ : (0 : Rat) ≤ start * ((grain : Rat)⁻¹ * ((grain : Rat)⁻¹ * (grain : Rat)⁻¹)) := Rat.mul_nonneg Rat.natCast_nonneg (by decide +kernel)
  have fade' : p / 15 * ((E.den : Rat) / E.num) ^ W.top * rate < 1 := by
    refine Std.lt_of_le_of_lt (Rat.mul_le_mul_of_nonneg_right (Rat.mul_le_mul_of_nonneg_right ?_ X₀) rate₀) fade
    rw [Rat.div_def, Rat.div_def]; exact Rat.mul_le_mul_of_nonneg_right small (by decide +kernel)
  have sum := under_spec X₀ rate₀ start₀ p₀pos fade (Rat.le_of_lt pos) small as _ under
  rw [show (d + 1) / 2 - 1 + 1 = (d + 1) / 2 by omega, ← left_first ((d + 1) / 2 - 1) (by omega) none] at sum
  have h := sum_fades_near (l := fun n => ((n + 1) * W.top + c)) (count := fun n => (nth n N : Nat)) long rate₀ fades start₀ x₀ (fun n hn => (all n hn).1)
    (fun n hn => by have := none n (by omega); simp only [this]; rfl) pos fade' sum (Rat.le_of_lt pos) Rat.le_refl way₀ way_le K
  rwa [show p / p = 1 by rw [Rat.div_def, Rat.mul_inv_cancel _ (Rat.ne_of_gt pos)], one_pow', Rat.mul_one] at h

end Memory
end LerProof
