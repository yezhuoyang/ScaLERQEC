import DecoderProof.Ways
import DecoderProof.RowsWeigh
/-!
# From edges to pairs, and back

Each set of edges pairs the nodes at which it is odd, and the paths between the partners are together not longer than the set (`pairs_of`).  In the
other direction, paths between partners are together a set of edges that is odd just at these nodes (`edges_of`).
-/
namespace DecoderProof
open Rows

theorem exists_top {p : Nat → Prop} {D : Nat} (some : p 0) (le : ∀ t, p t → t ≤ D) : ∃ t, p t ∧ ∀ s, p s → s ≤ t := by
  have : ∀ n t, D - t ≤ n → p t → ∃ t, p t ∧ ∀ s, p s → s ≤ t := by
    intro n
    induction n with
    | zero => exact fun t h i => ⟨t, i, fun s q => by have := le s q; omega⟩
    | succ n ih =>
      intro t h i
      by_cases q : ∃ s, p s ∧ t < s
      · obtain ⟨s, f, l⟩ := q
        exact ih s (by omega) f
      · exact ⟨t, i, fun s f => Nat.le_of_not_lt fun l => q ⟨s, f, l⟩⟩
  exact this D 0 (Nat.sub_le _ _) some

namespace Rows
variable {k K : Nat}

theorem total_at (a : Fin k) (n : Int) : total (fun v => if v = a then n else 0) = n := by
  rw [total_one a, if_pos rfl]
  have : total (fun x => if x = a then 0 else if x = a then n else 0) = 0 := (total_congr fun x => by split <;> rfl).trans total_zero
  omega

/-- The sum over some nodes. -/
theorem sum_le_total {φ : Fin K → Int} (pos : ∀ v, 0 ≤ φ v) {l : List (Fin K)} (nd : l.Nodup) : (l.map φ).sum ≤ total φ := by
  induction l generalizing φ with
  | nil => exact total_nonneg pos
  | cons a l ih =>
    have ⟨new, nd⟩ := List.nodup_cons.1 nd
    have := ih (φ := fun x => if x = a then 0 else φ x) (fun v => by (try dsimp only); split; exact Int.le_refl _; exact pos v) nd
    have same : (l.map fun x => if x = a then 0 else φ x) = l.map φ := List.map_congr_left fun x hx => if_neg fun e : x = a => new (e ▸ hx)
    rw [same] at this
    rw [total_one a, List.map_cons, List.sum_cons]; omega

theorem total_some {φ : Fin K → Int} (pos : ∀ v, 0 ≤ φ v) {node : Fin k → Fin K} (one : ∀ i j, node i = node j → i = j) :
    total (fun i => φ (node i)) ≤ total φ := by
  have := sum_le_total pos (l := (List.finRange k).map node)
    (List.Pairwise.map (R := (· ≠ ·)) node (fun a b ne e => ne (one a b e)) (nodup_finRange k))
  rwa [List.map_map] at this

/-- **One more edge**, from `a` to `b`: the partners change so that just the ends change between being paired and not. -/
theorem toggle {ρ : Fin k → Fin k → Nat} (own : ∀ a, ρ a a = 0) (sym : ∀ a b, ρ a b = ρ b a) (tri : ∀ a b c, ρ a c ≤ ρ a b + ρ b c)
    {f : Map k} (ff : ∀ v, f (f v) = v) (a b : Fin k) :
    ∃ g : Map k, (∀ v, g (g v) = v) ∧ (∀ v, g v ≠ v ↔ (f v ≠ v) ≠ ((a = v) ≠ (b = v))) ∧
      total (fun v => (ρ v (g v) : Int)) ≤ total (fun v => (ρ v (f v) : Int)) + 2 * ρ a b := by
  by_cases ab : a = b
  · subst ab; exact ⟨f, ff, fun v => by simp, by omega⟩
  by_cases p : f a = b
  · -- they were partners
    have q : f b = a := by rw [← p, ff]
    refine ⟨fun v => if v = a ∨ v = b then v else f v, fun v => ?_, fun v => ?_, ?_⟩
    · have := ff v; grind
    · have := ff v; grind
    · have := total_le (φ := fun v => (ρ v (if v = a ∨ v = b then v else f v) : Int)) (ψ := fun v => (ρ v (f v) : Int)) fun v => by
        by_cases h : v = a ∨ v = b
        · simp only [if_pos h, own]; exact Int.natCast_nonneg _
        · simp only [if_neg h]; exact Int.le_refl _
      show total (fun v => (ρ v (if v = a ∨ v = b then v else f v) : Int)) ≤ _
      omega
  · -- their partners get each other
    have ne : f a ≠ f b := fun e => ab (by rw [← ff a, e, ff])
    have q : f b ≠ a := fun e => p (by rw [← e, ff])
    refine ⟨fun v => if v = f a then f b else if v = f b then f a else if v = a ∨ v = b then v else f v, fun v => ?_, fun v => ?_, ?_⟩
    · have := ff v; have := ff a; have := ff b; grind
    · have := ff v; have := ff a; have := ff b; grind
    · have each : total (fun v => (ρ v (if v = f a then f b else if v = f b then f a else if v = a ∨ v = b then v else f v) : Int)) ≤
          total fun v => (ρ v (f v) : Int) + ((if v = f a then (ρ a b + ρ b (f b) : Int) else 0) + ((if v = f b then (ρ a b + ρ a (f a) : Int) else 0) +
            ((if v = a then (- ρ a (f a) : Int) else 0) + if v = b then (- ρ b (f b) : Int) else 0))) := total_le fun v => by
        have t1 := tri (f a) a (f b); have t2 := tri a b (f b); have t3 := tri (f b) b (f a); have t4 := tri b a (f a)
        have s1 := sym (f a) a; have s2 := sym (f b) b; have s3 := sym a b
        have o1 := own a; have o2 := own b
        have fa := ff a; have fb := ff b
        by_cases h1 : v = f a
        · subst h1
          by_cases h3 : f a = a
          · simp only [if_true, h3, ab, if_false, if_neg (h3 ▸ ne : ¬ a = f b)] at t1 t2 t3 t4 s1 s2 ⊢; omega
          · simp only [if_true, ne, h3, p, fa, if_false]; omega
        · by_cases h2 : v = f b
          · subst h2
            by_cases h4 : f b = b
            · have hc : ¬ b = a := fun e => ab e.symm
              have hb : ¬ b = f a := fun e => p e.symm
              simp only [h4, hb, hc, if_true, if_false] at t1 t2 t3 t4 s1 s2 ⊢; omega
            · simp only [if_true, h1, h4, q, fb, if_false]; omega
          · by_cases h3 : v = a
            · subst h3; simp only [h1, h2, ab, if_true, if_false, true_or]; omega
            · by_cases h4 : v = b
              · subst h4; simp only [h1, h2, h3, if_true, if_false, or_true]; omega
              · simp only [h1, h2, h3, h4, if_false, or_false]; omega
      rw [total_add, total_add, total_add, total_add, total_at, total_at, total_at, total_at] at each
      show total (fun v => (ρ v (if v = f a then f b else if v = f b then f a else if v = a ∨ v = b then v else f v) : Int)) ≤ _
      omega

/-- Two partners are two terms of the sum. -/
theorem two_le_total {φ : Fin k → Int} (pos : ∀ v, 0 ≤ φ v) {a b : Fin k} (ab : a ≠ b) : φ a + φ b ≤ total φ := by
  rw [total_one a, total_one b, if_neg (Ne.symm ab)]
  have := total_nonneg (φ := fun x => if x = b then 0 else if x = a then 0 else φ x) fun v => by
    try dsimp only
    split; exact Int.le_refl _
    split; exact Int.le_refl _
    exact pos v
  omega

end Rows

namespace IR.Named.Board
open Net
variable {B : Board} [good : B.Good]

/-- **A distance between all nodes**, which no edge exceeds, and which is at least as large as each number that `Far` gives. -/
theorem gauge (B : Board) [good : B.Good] (D : Nat) : ∃ ρ : Nat → Nat → Nat, (∀ a, ρ a a = 0) ∧ (∀ a b, ρ a b = ρ b a) ∧ (∀ a b c, ρ a c ≤ ρ a b + ρ b c) ∧
    (∀ e < B.graph.length, ρ (B.one e) (B.two e) ≤ B.weight e) ∧ ∀ p q φ, p ≤ B.detectors → q ≤ B.detectors → B.Far D p φ → φ q ≤ ρ p q := by
  let gap (a b t : Nat) : Prop := ∃ φ : Nat → Nat, B.Slow φ ∧ (∀ v, φ v ≤ D) ∧ (φ a = φ b + t ∨ φ b = φ a + t)
  have top (a b : Nat) : ∃ t, gap a b t ∧ ∀ s, gap a b s → s ≤ t := exists_top (D := D)
    ⟨fun _ => 0, fun _ _ => ⟨Nat.zero_le _, Nat.zero_le _⟩, fun _ => Nat.zero_le _, .inl rfl⟩ fun t ⟨φ, _, low, q⟩ => by have := low a; have := low b; omega
  have spec (a b : Nat) := (top a b).choose_spec
  refine ⟨fun a b => (top a b).choose, fun a => ?_, fun a b => ?_, fun a b c => ?_, fun e he => ?_, fun p q φ hp hq f => ?_⟩
  · obtain ⟨φ, _, _, q⟩ := (spec a a).1
    show (top a a).choose = 0; omega
  · refine Nat.le_antisymm ((spec b a).2 _ ?_) ((spec a b).2 _ ?_)
    · obtain ⟨φ, s, low, q⟩ := (spec a b).1; exact ⟨φ, s, low, q.symm⟩
    · obtain ⟨φ, s, low, q⟩ := (spec b a).1; exact ⟨φ, s, low, q.symm⟩
  · obtain ⟨φ, s, low, q⟩ := (spec a c).1
    have h1 := (spec a b).2 (φ a - φ b + (φ b - φ a)) ⟨φ, s, low, by omega⟩
    have h2 := (spec b c).2 (φ b - φ c + (φ c - φ b)) ⟨φ, s, low, by omega⟩
    show (top a c).choose ≤ (top a b).choose + (top b c).choose
    omega
  · obtain ⟨φ, s, low, q⟩ := (spec (B.one e) (B.two e)).1
    have := s e he
    show (top (B.one e) (B.two e)).choose ≤ _
    omega
  · refine (spec p q).2 _ ⟨fun v => if v ≤ B.detectors then φ v else 0, fun e he => ?_, fun v => ?_, .inr ?_⟩
    · simp only [if_pos (good.one_le e), if_pos (good.two_le e)]; exact f.slow e he
    · show (if _ then _ else _) ≤ _
      split
      · exact f.low v ‹_›
      · exact Nat.zero_le _
    · show (if _ then _ else _) = (if _ then _ else _) + _
      rw [if_pos hp, if_pos hq, f.zero, Nat.zero_add]

/-- **A set of edges pairs the nodes at which it is odd.** -/
theorem pairs_of {ρ : Nat → Nat → Nat} (own : ∀ a, ρ a a = 0) (sym : ∀ a b, ρ a b = ρ b a) (tri : ∀ a b c, ρ a c ≤ ρ a b + ρ b c)
    (edge : ∀ e < B.graph.length, ρ (B.one e) (B.two e) ≤ B.weight e) (x : Choice) :
    ∃ f : Map (B.detectors + 1), (∀ v, f (f v) = v) ∧ (∀ v, f v ≠ v ↔ B.net.sees x v = true) ∧ total (fun v => (ρ v (f v) : Int)) ≤ 2 * B.graph.weight x := by
  have all : ∀ j ≤ B.graph.length, ∃ f : Map (B.detectors + 1), (∀ v, f (f v) = v) ∧
      (∀ v, f v ≠ v ↔ par j (fun e => x e && (decide (B.one e = v) ^^ decide (B.two e = v))) = true) ∧
      total (fun v => (ρ v (f v) : Int)) ≤ 2 * (tot j fun e => if x e then B.weight e else 0 : Nat) := by
    intro j
    induction j with
    | zero => exact fun _ => ⟨id, fun _ => rfl, fun v => by simp [par], by
        rw [total_congr (ψ := fun _ => 0) fun v => by show ((ρ v v : Nat) : Int) = 0; rw [own]; rfl, total_zero]; exact Int.le_refl _⟩
    | succ j ih =>
      intro hj
      obtain ⟨f, ff, odd, le⟩ := ih (by omega)
      by_cases q : x j = true
      · have h1 := good.one_le j; have h2 := good.two_le j
        obtain ⟨g, gg, new, le'⟩ := toggle (ρ := fun a b : Fin (B.detectors + 1) => ρ a b) (fun a => own a) (fun a b => sym a b) (fun a b c => tri a b c) ff
          ⟨B.one j, by omega⟩ ⟨B.two j, by omega⟩
        refine ⟨g, gg, fun v => (new v).trans ?_, ?_⟩
        · have := odd v
          simp only [par, q, Bool.true_and]
          rw [show (f v ≠ v) = _ from propext this]
          simp only [Fin.ext_iff]
          generalize par j _ = s
          by_cases a : B.one j = v <;> by_cases b : B.two j = v <;> cases s <;> simp [a, b]
        · have := edge j (by omega)
          simp only [tot, q, if_true]
          have le' : total (fun v => (ρ v (g v) : Int)) ≤ total (fun v => (ρ v (f v) : Int)) + 2 * ρ (B.one j) (B.two j) := le'
          omega
      · refine ⟨f, ff, fun v => ?_, ?_⟩
        · rw [odd v, par]; simp [q]
        · simp only [tot, q]; simpa using le
  obtain ⟨f, ff, odd, le⟩ := all _ (Nat.le_refl _)
  refine ⟨f, ff, odd, ?_⟩
  rw [weight_length]; exact le

/-- The same for a list of just these nodes. -/
theorem partners {k : Nat} {ρ : Nat → Nat → Nat} (own : ∀ a, ρ a a = 0) (sym : ∀ a b, ρ a b = ρ b a) (tri : ∀ a b c, ρ a c ≤ ρ a b + ρ b c)
    (edge : ∀ e < B.graph.length, ρ (B.one e) (B.two e) ≤ B.weight e) {x : Choice} {node : Nat → Nat} (low : ∀ i < k, node i ≤ B.detectors)
    (one : ∀ i j, i < k → j < k → node i = node j → i = j) (odd : ∀ v ≤ B.detectors, B.net.sees x v = true ↔ ∃ i < k, node i = v) :
    ∃ g : Map k, (∀ v, g (g v) = v) ∧ (∀ v, g v ≠ v) ∧ total (fun v => (ρ (node v) (node (g v)) : Int)) ≤ 2 * B.graph.weight x := by
  obtain ⟨f, ff, odd', le⟩ := pairs_of own sym tri edge x
  let node' (i : Fin k) : Fin (B.detectors + 1) := ⟨node i, by have := low i i.isLt; omega⟩
  have inj (i j : Fin k) (e : node' i = node' j) : i = j := Fin.ext (one i j i.isLt j.isLt (Fin.mk.inj e))
  have moves (i : Fin k) : f (node' i) ≠ node' i := (odd' _).2 ((odd _ (low i i.isLt)).2 ⟨i, i.isLt, rfl⟩)
  have some (i : Fin k) : ∃ j : Fin k, node' j = f (node' i) := by
    have : f (f (node' i)) ≠ f (node' i) := by rw [ff]; exact (moves i).symm
    obtain ⟨j, hj, e⟩ := (odd _ (by have := (f (node' i)).isLt; omega)).1 ((odd' _).1 this)
    exact ⟨⟨j, hj⟩, Fin.ext e⟩
  have spec (i : Fin k) := (some i).choose_spec
  refine ⟨fun i => (some i).choose, fun i => inj _ _ ?_, fun i e => ?_, ?_⟩
  · rw [spec, spec, ff]
  · have := spec i
    rw [show (some i).choose = i from e] at this; exact moves i this.symm
  · have := total_some (φ := fun v => (ρ v (f v) : Int)) (fun _ => Int.natCast_nonneg _) inj
    refine Int.le_trans (Int.le_of_eq (total_congr fun i => ?_)) (Int.le_trans this le)
    have := congrArg Fin.val (spec i)
    show ((ρ (node i) (node (some i).choose) : Nat) : Int) = _
    rw [show node (some i).choose = (f (node' i)).val from this]

/-- **Paths between partners are together a set of edges**: here is one more pair, of the nodes `j` and `M j`. -/
theorem join {k : Nat} {M : Map k} (MM : ∀ v, M (M v) = v) {node : Nat → Nat} (one : ∀ i j, i < k → j < k → node i = node j → i = j) {d : Fin k → Fin k → Nat}
    (sym : ∀ u v, d u v = d v u) {x : Choice} {j : Fin k} (lt : j < M j) {o : Nat} (w : B.Way (node j) (node (M j)) (d j (M j)) o)
    (odd : ∀ v ≤ B.detectors, B.net.sees x v = true ↔ ∃ i : Fin k, (i < j ∨ M i < j) ∧ node i = v)
    (le : (2 * B.graph.weight x : Int) ≤ total fun v => if v < j ∨ M v < j then (d v (M v) : Int) else 0) :
    ∃ y : Choice, (∀ v ≤ B.detectors, B.net.sees y v = true ↔ ∃ i : Fin k, (i.val < j + 1 ∨ (M i).val < j + 1) ∧ node i = v) ∧
      ((2 * B.graph.weight y : Int) ≤ total fun v => if v.val < j + 1 ∨ (M v).val < j + 1 then (d v (M v) : Int) else 0) ∧
      B.graph.observables y = B.graph.observables x ^^^ o := by
  obtain ⟨z, s, l, rfl⟩ := w
  have ne : node j ≠ node (M j) := fun e => by have := one _ _ j.isLt (M j).isLt e; omega
  have jM := MM j
  refine ⟨fun e => x e ^^ z e, fun v hv => ?_, ?_, B.graph.observables_xor⟩
  · rw [sees_xor, s v hv]
    have := odd v hv
    by_cases a : node j = v
    · have no : ¬ B.net.sees x v = true := fun h => by
        obtain ⟨i, lt', e⟩ := this.1 h
        have : i = j := Fin.ext (one _ _ i.isLt j.isLt (e.trans a.symm))
        subst this; omega
      have b : ¬ node (M j) = v := fun b => ne (a.trans b.symm)
      simp only [a, b, Bool.eq_false_iff.2 no]
      exact ⟨fun _ => ⟨j, .inl (Nat.lt_succ_self _), a⟩, fun _ => by simp⟩
    · by_cases b : node (M j) = v
      · have no : ¬ B.net.sees x v = true := fun h => by
          obtain ⟨i, lt', e⟩ := this.1 h
          have : i = M j := Fin.ext (one _ _ i.isLt (M j).isLt (e.trans b.symm))
          subst this; rw [MM] at lt'; omega
        simp only [a, b, Bool.eq_false_iff.2 no]
        exact ⟨fun _ => ⟨M j, .inr (by rw [MM]; exact Nat.lt_succ_self _), b⟩, fun _ => by simp⟩
      · simp only [a, b, decide_false, Bool.xor_false, this]
        refine ⟨fun ⟨i, h, e⟩ => ⟨i, by omega, e⟩, fun ⟨i, h, e⟩ => ⟨i, ?_, e⟩⟩
        have h1 : i.val ≠ j := fun q => a (by rw [← q]; exact e)
        have h2 : (M i).val ≠ j := fun q => b (by rw [← Fin.ext q, MM]; exact e)
        omega
  · have := B.graph.weight_xor (x := x) (y := z)
    have more : total (fun v => (if v < j ∨ M v < j then (d v (M v) : Int) else 0) + ((if v = j then (d j (M j) : Int) else 0) + if v = M j then (d j (M j) : Int) else 0)) ≤
        total fun v => if v.val < j + 1 ∨ (M v).val < j + 1 then (d v (M v) : Int) else 0 := total_le fun v => by
      have pos : (0 : Int) ≤ d v (M v) := Int.natCast_nonneg _
      by_cases a : v = j
      · subst a
        rw [if_neg (by omega), if_pos rfl, if_neg (by omega), if_pos (.inl (Nat.lt_succ_self _))]; omega
      · by_cases b : v = M j
        · subst b
          rw [if_neg (by rw [MM]; omega), if_neg a, if_pos rfl, if_pos (.inr (by rw [MM]; exact Nat.lt_succ_self _)), MM, sym]; omega
        · rw [if_neg a, if_neg b]
          split
          · rw [if_pos (by omega)]; omega
          · split <;> omega
    rw [total_add, total_add, total_at, total_at] at more
    omega

/-- **While shortest paths are searched, no number is below the distance.** -/
theorem Near.above {D p : Nat} {f w φ : Nat → Nat} (N : B.Near D p f w) (hp : p ≤ B.detectors) (d : B.Far D p φ) (v : Nat) (hv : v ≤ B.detectors) : φ v ≤ f v := by
  by_cases lt : f v < D
  · by_cases e : v = p
    · rw [e, d.zero]; exact Nat.zero_le _
    obtain ⟨x, sees, weighs, _⟩ := N.real v hv lt
    obtain ⟨ρ, own, sym, tri, edge, far⟩ := gauge B D
    obtain ⟨g, gg, gm, le⟩ := pairs_of own sym tri edge x
    -- `x` is odd at `p` and `v` only, so these two are a pair
    have only (u : Fin (B.detectors + 1)) (h : g u ≠ u) : u.val = p ∨ u.val = v := by
      have := (gm u).1 h
      rw [sees u (by omega)] at this
      by_cases a : p = u.val
      · exact .inl a.symm
      · by_cases b : v = u.val
        · exact .inr b.symm
        · simp [a, b] at this
    let v' : Fin (B.detectors + 1) := ⟨v, by omega⟩
    have moved : g v' ≠ v' := (gm v').2 (by rw [show (v'.val) = v from rfl, sees v hv]; simp [Ne.symm e])
    have to : (g v').val = p := (only (g v') (by rw [gg]; exact fun h => moved h.symm)).resolve_right fun h => moved (Fin.ext h)
    have two := Rows.two_le_total (φ := fun v => (ρ v (g v) : Int)) (fun _ => Int.natCast_nonneg _) moved.symm
    simp only [gg, to, sym p v'] at two
    have := far p v φ hp hv d
    have : ρ v p = ρ p v := sym v p
    have two : (ρ v p : Int) + ρ v p ≤ _ := two
    omega
  · have := d.low v hv; omega

end IR.Named.Board
end DecoderProof
