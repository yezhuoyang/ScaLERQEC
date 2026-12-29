import LerProof.EveryCount
import LerProof.EveryCircuit
/-!
# When every lightest `C` has `L(C) ≠ L(T)`

`T` are the errors and `C'` are other edges with the same ends, `∂C' = ∂T`, but `L(C') ≠ L(T)`.  Every node has a height `y`, 0 at the near side and `Y` at the far
side, and no edge weighs less than the difference of the heights of its ends.  A correction `C` with `∂C = ∂T` and `L(C) = L(T)` leads together with
`C'` from side to side, so it climbs all that `C'` does not climb:

    w(C) ≥ Y - Σ_{e ∈ C'} Δy(e)

If this is more than `w(C')`, then no lightest correction has `L(C) = L(T)` (`Net.cut`).  For the memory the height of a level is the sum of the least
weights of a step over each level below it (`Weights.height`), and `C'` is any list of steps (`cut_steps`).
-/
namespace LerProof
open DecoderProof

/-- A list without repetitions sums to at most as much as one that has all its members. -/
theorem sum_le_of_members {l k : List Nat} (f : Nat → Nat) (nodup : l.Nodup) (h : ∀ i ∈ l, i ∈ k) : (l.map f).sum ≤ (k.map f).sum := by
  induction l generalizing k with
  | nil => exact Nat.zero_le _
  | cons a l ih =>
    obtain ⟨hn, nodup⟩ := List.nodup_cons.1 nodup
    obtain ⟨s, t, rfl⟩ := List.append_of_mem (h a List.mem_cons_self)
    have := ih (k := s ++ t) nodup fun i hi => by
      have := h i (.tail _ hi)
      simp only [List.mem_append, List.mem_cons] at this ⊢
      rcases this with h | rfl | h
      · exact .inl h
      · exact absurd hi hn
      · exact .inr h
    simp only [List.map_cons, List.sum_cons, List.map_append, List.sum_append] at this ⊢; omega

theorem sum_add (f g : Nat → Nat) (l : List Nat) : (l.map fun i => f i + g i).sum = (l.map f).sum + (l.map g).sum := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.map_cons, List.map_cons, List.map_cons, List.sum_cons, List.sum_cons, List.sum_cons, ih]; omega

namespace Net
variable {N : Net}

/-- The difference of the heights of the two ends of an edge. -/
def climb (N : Net) (y : Nat → Nat) (i : Nat) : Nat := (y (N.u i) - y (N.v i)) + (y (N.v i) - y (N.u i))

theorem Walk.climbs (y : Nat → Nat) {a b : Nat} {T : List Dart} (h : N.Walk a T b) : y b ≤ y a + ((edges T).map (N.climb y)).sum := by
  induction T generalizing a with
  | nil => cases h; exact Nat.le_add_right _ _
  | cons d T ih =>
    obtain ⟨⟨_, ends, _⟩, rfl, hT⟩ := h
    have := ih hT
    have one : y d.b ≤ y d.a + N.climb y d.i := by
      unfold climb; rcases ends with ⟨h₁, h₂⟩ | ⟨h₁, h₂⟩ <;> rw [h₁, h₂] <;> omega
    show y b ≤ y d.a + (N.climb y d.i + ((edges T).map (N.climb y)).sum)
    omega

theorem len_sum (l : List Nat) : N.len l = (l.map N.w).sum := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [len, List.map_cons, List.sum_cons, ih]

/-- **The cut.**  `k` together weigh and climb less than all heights: then every lightest choice with the same ends as `k` is on the same side. -/
theorem cut (ok : N.Ok) {y : Nat → Nat} (steps : ∀ i < N.m, N.climb y i ≤ N.w i) {k : List Nat} (hk : ∀ i ∈ k, i < N.m)
    (small : y N.near + (k.map fun i => N.w i + N.climb y i).sum < y N.far) {x : Choice} (light : N.Light 0 x) (same : ∀ a < N.n, N.odd x a = N.bd k a) :
    N.odd x N.near = N.bd k N.near := by
  refine Classical.byContradiction fun other => ?_
  obtain ⟨T, walk, nodup, -, on, -⟩ := trail ok (toggle x k) (fun a ha => by rw [odd_toggle N x hk, same a ha, Bool.xor_self])
    (by rw [odd_toggle N x hk]; revert other; cases N.odd x N.near <;> cases N.bd k N.near <;> simp)
  have total := walk.climbs y
  -- the edges of the walk that are not in `k` are in `x`
  let l := (edges T).filter fun i => i ∉ k
  let m := (edges T).filter fun i => i ∈ k
  have split : ((edges T).map (N.climb y)).sum = (l.map (N.climb y)).sum + (m.map (N.climb y)).sum := by
    have := ((List.filter_append_perm (fun i => decide (i ∉ k)) (edges T)).map (N.climb y)).sum_nat
    rw [List.map_append, List.sum_append] at this
    rw [← this]
    congr 3
    exact List.filter_congr fun i _ => by simp
  have inside : ∀ i ∈ l, i < N.m ∧ x i = true := fun i hi => by
    obtain ⟨hi, off⟩ := List.mem_filter.1 hi
    have off : i ∉ k := of_decide_eq_true off
    obtain ⟨c, hc, rfl⟩ := List.mem_map.1 hi
    have := on c hc
    rw [toggle_other x off] at this
    have all : ∀ {a b : Nat} {T : List Dart}, N.Walk a T b → ∀ c ∈ T, c.i < N.m := by
      intro a b T
      induction T generalizing a with
      | nil => exact fun _ => nofun
      | cons d T ih => exact fun h => List.forall_mem_cons.2 ⟨h.1.1, ih h.2.2⟩
    exact ⟨all walk c hc, this⟩
  have most : (m.map (N.climb y)).sum ≤ (k.map (N.climb y)).sum :=
    sum_le_of_members _ (nodup.filter _) fun i hi => of_decide_eq_true (List.mem_filter.1 hi).2
  have less : (l.map (N.climb y)).sum ≤ N.len l := by
    rw [len_sum]
    have : ∀ l : List Nat, (∀ i ∈ l, i < N.m) → (l.map (N.climb y)).sum ≤ (l.map N.w).sum := fun l => by
      induction l with
      | nil => exact fun _ => Nat.le_refl _
      | cons a l ih =>
        intro h
        have := steps a (h a List.mem_cons_self)
        have := ih fun i hi => h i (.tail _ hi)
        simp only [List.map_cons, List.sum_cons]; omega
    exact this l fun i hi => (inside i hi).1
  have saved : N.wt (toggle x l) + N.len l = N.wt x := wt_toggle_eq (nodup.filter _) inside
  have zero : N.wt quiet = 0 := by
    have : ∀ m, tot m (fun i => if quiet i then N.w i else 0) = 0 := fun m => by
      induction m with
      | zero => rfl
      | succ m ih => rw [tot, ih]; rfl
    exact this _
  have none : ∀ a, N.odd quiet a = false := fun a => by
    have : ∀ m, par m (fun i => quiet i && N.inc i a) = false := fun m => by
      induction m with
      | zero => rfl
      | succ m ih => rw [par, ih]; rfl
    exact this _
  have best := light (toggle quiet k) fun a ha => by rw [odd_toggle N _ hk, none, Bool.false_xor, same a ha]
  have weigh := wt_toggle_le N quiet hk
  have add := sum_add N.w (N.climb y) k
  rw [len_sum] at weigh
  omega

/-- The other edges as a choice. -/
theorem cut_bad (ok : N.Ok) {y : Nat → Nat} (steps : ∀ i < N.m, N.climb y i ≤ N.w i) {k : List Nat} (hk : ∀ i ∈ k, i < N.m)
    (small : y N.near + (k.map fun i => N.w i + N.climb y i).sum < y N.far) : ¬ N.Bad 0 (toggle quiet k) := by
  have none : ∀ a, N.odd quiet a = false := fun a => by
    have : ∀ m, par m (fun i => quiet i && N.inc i a) = false := fun m => by
      induction m with
      | zero => rfl
      | succ m ih => rw [par, ih]; rfl
    exact this _
  have odd (a : Nat) : N.odd (toggle quiet k) a = N.bd k a := by rw [odd_toggle N _ hk, none, Bool.false_xor]
  rintro ⟨x, light, same, other⟩
  exact other ((cut ok steps hk small light fun a ha => (same a ha).trans (odd a)).trans (odd _).symm)

end Net

namespace Memory
open Track

/-- All bits together. -/
def xors (l : List Nat) : Nat := l.foldr (· ^^^ ·) 0

@[simp] theorem xors_nil : xors [] = 0 := rfl
@[simp] theorem xors_cons (a : Nat) (l : List Nat) : xors (a :: l) = a ^^^ xors l := rfl
theorem xors_append (l m : List Nat) : xors (l ++ m) = xors l ^^^ xors m := by
  induction l with
  | nil => exact (Nat.zero_xor _).symm
  | cons a l ih => rw [List.cons_append, xors_cons, ih, xors_cons, Nat.xor_assoc]

/-- What a value and its twin say to a decoder that gets the lowest `n` bits. -/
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

variable {W : Weights} {d r : Nat}

/-- The weights do not change what is seen of the edges. -/
theorem heavy_marks (y : Choice) : (net d r).graph.syndrome y = (heavy W d r).graph.syndrome y ∧
    (net d r).graph.observables y = (heavy W d r).graph.observables y := by
  have all : ∀ (l : List Nat) (f f' : Nat → Edge), (∀ i, (f i).dets = (f' i).dets ∧ (f i).obs = (f' i).obs) →
      ∀ y, Graph.syndrome (l.map f) y = Graph.syndrome (l.map f') y ∧ Graph.observables (l.map f) y = Graph.observables (l.map f') y := by
    intro l f f' h
    induction l with
    | nil => exact fun _ => ⟨rfl, rfl⟩
    | cons i l ih => intro y; simp only [List.map_cons, Graph.syndrome, Graph.observables, h i, ih, and_self]
  refine all (List.range (net d r).m) (fun i => ⟨(net d r).w i, [(net d r).u i, (net d r).v i].filter (· < (net d r).n), if (net d r).inc i (net d r).near then [0] else []⟩)
    (fun i => ⟨(heavy W d r).w i, [(net d r).u i, (net d r).v i].filter (· < (net d r).n), if (net d r).inc i (net d r).near then [0] else []⟩) (fun _ => ⟨rfl, rfl⟩) y

/-- The least weight of a step from level `l` to the next one. -/
def Weights.ledge (W : Weights) (d l : Nat) : Nat := if l = 0 ∨ l + 1 = d then W.side else W.level

/-- **The height of a level**: at least so much has to be climbed from the near side. -/
def Weights.height (W : Weights) (d : Nat) : Nat → Nat
  | 0 => 0
  | l + 1 => W.height d l + W.ledge d l

/-- What a step weighs and climbs. -/
def Weights.cost (W : Weights) (d : Nat) (e : Point × Point) : Nat := W.weight d e + if e.2.1 = e.1.1 then 0 else W.ledge d e.1.1

/-- What is seen of a step. -/
def sign (d r : Nat) (e : Point × Point) : Nat := code d r e.1 ^^^ code d r e.2

/-- The height of a node of the graph. -/
def nodeHeight (W : Weights) (d r a : Nat) : Nat := if a = (net d r).near then 0 else if a = (net d r).far then W.height d d else W.height d (place d r a).1

theorem pick_toggle (k : List (Point × Point)) (hk : ∀ e ∈ k, e ∈ steps d r) :
    pick (signs d r) (Net.toggle quiet (k.map (index d r))) = xors (k.map (sign d r)) := by
  induction k with
  | nil => exact pick_quiet _
  | cons e k ih =>
    obtain ⟨he, hk⟩ := List.forall_mem_cons.1 hk
    have at_index : (steps d r)[index d r e]? = some e := (List.getElem?_eq_getElem (index_lt he)).trans (congrArg some (at_idxOf he (index_lt he)))
    have one : (signs d r)[index d r e]? = some (sign d r e) := by rw [signs, List.getElem?_map, at_index]; rfl
    have := (Does.edge one).flips (Net.toggle quiet (k.map (index d r)))
    rw [ih hk] at this
    rw [List.map_cons, List.map_cons, xors_cons, Nat.xor_comm]
    exact this

section
variable (good : W.Good) (odd : d % 2 = 1) (hd : 2 ≤ d)
include good odd hd

/-- The cost of a step is what it weighs and climbs in the graph. -/
private theorem climb_step {e : Point × Point} (he : e ∈ steps d r) :
    (heavy W d r).climb (nodeHeight W d r) (index d r e) = (if e.2.1 = e.1.1 then 0 else W.ledge d e.1.1) ∧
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
  · show (nodeHeight W d r ((net d r).u _) - nodeHeight W d r ((net d r).v _)) + (nodeHeight W d r ((net d r).v _) - nodeHeight W d r ((net d r).u _)) = _
    rw [net_u he, net_v he, low, high]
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

/-- **When every lightest `C` has `L(C) ≠ L(T)`.**  `v` has the bits that are seen of the errors, the changes and above them `L(T)`.  The steps `k` make
the same changes and the other `L`, and together they weigh and climb less than the whole height. -/
theorem cut_steps {k : List (Point × Point)} (hk : ∀ e ∈ k, e ∈ steps d r) (small : (k.map (W.cost d)).sum < W.height d d) {v : Nat}
    (closes : xors (k.map (sign d r)) = v ^^^ 2 ^ (net d r).n) {x : Choice} (best : (heavy W d r).graph.Best (v % 2 ^ (net d r).n) x) :
    (heavy W d r).graph.observables x ≠ v / 2 ^ (net d r).n := by
  have ok := heavy_ok (r := r) good odd hd
  let c := Net.toggle quiet (k.map (index d r))
  have hk' : ∀ i ∈ k.map (index d r), i < (heavy W d r).m := fun i hi => by
    obtain ⟨e, he, rfl⟩ := List.mem_map.1 hi; exact index_lt (hk e he)
  have bad : ¬ (heavy W d r).Bad 0 c := by
    refine Net.cut_bad ok (y := nodeHeight W d r) (fun i hi => ?_) hk' ?_
    · obtain ⟨e, he, rfl⟩ := edge_step (d := d) (r := r) hi
      have := climb_step good odd hd he
      rw [this.1, heavy_w he]; exact this.2
    · have far : nodeHeight W d r (heavy W d r).far = W.height d d := by
        show nodeHeight W d r (net d r).far = _
        rw [nodeHeight, if_neg (by simp only [Net.far, Net.near]; omega), if_pos rfl]
      have near : nodeHeight W d r (heavy W d r).near = 0 := if_pos rfl
      rw [far, near, Nat.zero_add, List.map_map]
      refine Nat.lt_of_le_of_lt (Nat.le_of_eq (congrArg List.sum (List.map_congr_left fun e he => ?_))) small
      show (heavy W d r).w (index d r e) + (heavy W d r).climb _ (index d r e) = _
      rw [(climb_step good odd hd (hk e he)).1, heavy_w (hk e he)]; rfl
  -- what is seen of the other steps
  have marks := heavy_marks (W := W) (d := d) (r := r) c
  have lt : (heavy W d r).graph.syndrome c < 2 ^ (net d r).n := Net.seen_lt (N := heavy W d r) c
  have seen := (pick_toggle k hk).symm.trans (pick_signs odd hd c)
  rw [closes, marks.1, marks.2] at seen
  obtain ⟨low, high⟩ := twin_values v (net d r).n
  rw [seen, Nat.mul_add_mod, Nat.mod_eq_of_lt lt] at low
  rw [seen, Nat.mul_add_div (Nat.two_pow_pos _), Nat.div_eq_of_lt lt, Nat.add_zero] at high
  intro same
  exact bad (ambiguous_bad Net.names c ⟨x, low ▸ best, fun e => high (e.symm.trans same)⟩)
end

end Memory
end LerProof
