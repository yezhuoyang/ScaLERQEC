import DecoderProof.Netted
import DecoderProof.Below
import DecoderProof.RowsRise
/-!
# Shortest paths

`Slow φ` says that the numbers `φ` of the two ends of an edge differ by at most its weight.  Then `φ` is nowhere above the distance.  The largest of
these functions with `φ p = 0` is the distance from `p` (`Far.greatest`), as far as `D`.  A node whose number is not yet the distance has a neighbour from which
it gets it (`Far.progress`), so each round over all edges makes at least one more number right.
-/
namespace DecoderProof.IR.Named
open Net

namespace Board
variable (B : Board) [good : B.Good]

/-- The numbers of the ends of an edge differ by at most its weight. -/
def Slow (φ : Nat → Nat) : Prop := ∀ e < B.graph.length, φ (B.one e) ≤ φ (B.two e) + B.weight e ∧ φ (B.two e) ≤ φ (B.one e) + B.weight e

/-- Such numbers up to `D`, and `p` has 0. -/
structure Far (D p : Nat) (φ : Nat → Nat) : Prop where
  zero : φ p = 0
  low : ∀ v ≤ B.detectors, φ v ≤ D
  slow : B.Slow φ

/-- Edges from `p` to `v` that weigh at most `c` and flip `o`. -/
def Way (p v c o : Nat) : Prop := ∃ x : Choice, (∀ u ≤ B.detectors, B.net.sees x u = (decide (p = u) ^^ decide (v = u))) ∧ B.graph.weight x ≤ c ∧
  B.graph.observables x = o

variable {B} {D p : Nat}

/-- **The distances**, as far as `D`. -/
theorem Far.greatest (hp : p ≤ B.detectors) : ∃ δ, B.Far D p δ ∧ ∀ φ, B.Far D p φ → ∀ v ≤ B.detectors, φ v ≤ δ v := by
  have most (v : Nat) (hv : v ≤ B.detectors) : ∃ t, (∃ φ, B.Far D p φ ∧ φ v = t) ∧ ∀ φ, B.Far D p φ → φ v ≤ t := by
    have : ∀ n t, D - t ≤ n → (∃ φ, B.Far D p φ ∧ φ v = t) → ∃ t, (∃ φ, B.Far D p φ ∧ φ v = t) ∧ ∀ φ, B.Far D p φ → φ v ≤ t := by
      intro n
      induction n with
      | zero => exact fun t h i => ⟨t, i, fun φ f => by have := f.low v hv; omega⟩
      | succ n ih =>
        intro t h i
        by_cases q : ∃ φ, B.Far D p φ ∧ t < φ v
        · obtain ⟨φ, f, l⟩ := q
          exact ih (φ v) (by omega) ⟨φ, f, rfl⟩
        · exact ⟨t, i, fun φ f => Nat.le_of_not_lt fun l => q ⟨φ, f, l⟩⟩
    exact this D 0 (Nat.sub_le _ _) ⟨fun _ => 0, ⟨rfl, fun _ _ => Nat.zero_le _, fun _ _ => ⟨Nat.zero_le _, Nat.zero_le _⟩⟩, rfl⟩
  classical
  have pick : ∃ δ : Nat → Nat, ∀ v ≤ B.detectors, (∃ φ, B.Far D p φ ∧ φ v = δ v) ∧ ∀ φ, B.Far D p φ → φ v ≤ δ v :=
    ⟨fun v => if h : v ≤ B.detectors then (most v h).choose else 0, fun v hv => by simp only [dif_pos hv]; exact (most v hv).choose_spec⟩
  obtain ⟨δ, hδ⟩ := pick
  refine ⟨δ, ⟨?_, fun v hv => ?_, fun e he => ?_⟩, fun φ f v hv => (hδ v hv).2 φ f⟩
  · obtain ⟨φ, f, e⟩ := (hδ p hp).1; rw [← e, f.zero]
  · obtain ⟨φ, f, e⟩ := (hδ v hv).1; rw [← e]; exact f.low v hv
  · have h1 := good.one_le e; have h2 := good.two_le e
    constructor
    · obtain ⟨φ, f, q⟩ := (hδ _ h1).1
      have := (hδ _ h2).2 φ f; have := (f.slow e he).1; omega
    · obtain ⟨φ, f, q⟩ := (hδ _ h2).1
      have := (hδ _ h1).2 φ f; have := (f.slow e he).2; omega

/-- The two ends of an edge, in one of the two orders. -/
def Ends (B : Board) (e a b : Nat) : Prop := (a = B.one e ∧ b = B.two e) ∨ (a = B.two e ∧ b = B.one e)

omit good in
/-- **As long as a number is too large, there is an edge that makes one right.** -/
theorem Far.progress {δ f : Nat → Nat} (d : B.Far D p δ) (greatest : ∀ φ, B.Far D p φ → ∀ v ≤ B.detectors, φ v ≤ δ v) (above : ∀ v ≤ B.detectors, δ v ≤ f v)
    (low : ∀ v ≤ B.detectors, f v ≤ D) (root : f p = 0) {v : Nat} (hv : v ≤ B.detectors) (no : f v ≠ δ v) :
    ∃ e < B.graph.length, ∃ a b, B.Ends e a b ∧ f a = δ a ∧ f b ≠ δ b ∧ δ a + B.weight e ≤ δ b := by
  refine Classical.byContradiction fun none => ?_
  obtain ⟨ψ, same, more⟩ : ∃ ψ : Nat → Nat, (∀ u, f u = δ u → ψ u = δ u) ∧ ∀ u, f u ≠ δ u → ψ u = δ u + 1 :=
    ⟨fun u => if f u = δ u then δ u else δ u + 1, fun u h => if_pos h, fun u h => if_neg h⟩
  have := greatest ψ ⟨(same p (root.trans d.zero.symm)).trans d.zero, fun u hu => ?_, fun e he => ?_⟩ v hv
  · have := more v no; omega
  · have := above u hu; have := low u hu; have := d.low u hu
    by_cases q : f u = δ u
    · rw [same u q]; omega
    · rw [more u q]; omega
  · have s := d.slow e he
    have n1 : ¬ (f (B.one e) = δ (B.one e) ∧ f (B.two e) ≠ δ (B.two e) ∧ δ (B.one e) + B.weight e ≤ δ (B.two e)) :=
      fun q => none ⟨e, he, _, _, .inl ⟨rfl, rfl⟩, q⟩
    have n2 : ¬ (f (B.two e) = δ (B.two e) ∧ f (B.one e) ≠ δ (B.one e) ∧ δ (B.two e) + B.weight e ≤ δ (B.one e)) :=
      fun q => none ⟨e, he, _, _, .inr ⟨rfl, rfl⟩, q⟩
    by_cases q1 : f (B.one e) = δ (B.one e) <;> by_cases q2 : f (B.two e) = δ (B.two e)
    · rw [same _ q1, same _ q2]; exact s
    · rw [same _ q1, more _ q2]; omega
    · rw [more _ q1, same _ q2]; omega
    · rw [more _ q1, more _ q2]; omega

/-! ## Paths -/

theorem weight_only {e : Nat} (h : e < B.graph.length) : B.graph.weight (only e) = B.weight e := by
  rw [weight_length]
  have := tot_one' (n := B.graph.length) (v := e) h (f := B.weight)
  rw [← this]
  exact tot_congr fun i _ => by simp [only]

omit good in
theorem observables_only {e : Nat} (h : e < B.graph.length) : B.graph.observables (only e) = B.flips e := by
  refine Nat.eq_of_testBit_eq fun i => ?_
  rw [observables_bit]
  have := par_pick (n := B.graph.length) (v := e) h (S := fun j => (B.flips j).testBit i)
  rw [← this]
  exact par_congr fun j _ => Bool.and_comm _ _

theorem Way.none {p : Nat} : B.Way p p 0 0 :=
  ⟨quiet, fun u _ => by rw [sees_none, Bool.xor_self], by
    rw [weight_length]; exact Nat.le_of_eq ((tot_congr fun _ _ => rfl).trans tot_none), Nat.eq_of_testBit_eq fun i => by
    rw [observables_bit, Nat.zero_testBit]; exact (par_congr fun _ _ => Bool.false_and _).trans par_false⟩

/-- One more edge. -/
theorem Way.on {a b c o e : Nat} (w : B.Way p a c o) (he : e < B.graph.length) (ends : B.Ends e a b) : B.Way p b (c + B.weight e) (o ^^^ B.flips e) := by
  obtain ⟨x, s, l, rfl⟩ := w
  refine ⟨fun i => x i ^^ only e i, fun u hu => ?_, ?_, ?_⟩
  · rw [sees_xor, s u hu, sees_only he]
    show (_ ^^ (decide (B.one e = u) ^^ decide (B.two e = u))) = _
    rcases ends with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> generalize decide (p = u) = i <;> generalize decide (B.one e = u) = j <;>
      generalize decide (B.two e = u) = k <;> cases i <;> cases j <;> cases k <;> rfl
  · have := B.graph.weight_xor (x := x) (y := only e)
    rw [weight_only he] at this; omega
  · rw [B.graph.observables_xor, observables_only he]

/-! ## One round over all edges -/

/-- The numbers `f` while shortest paths from `p` are searched, and what the paths flip. -/
structure Near (B : Board) [B.Good] (D p : Nat) (f w : Nat → Nat) : Prop where
  root : f p = 0
  low : ∀ v ≤ B.detectors, f v ≤ D
  real : ∀ v ≤ B.detectors, f v < D → B.Way p v (f v) (w v)

/-- A shorter path over an edge. -/
theorem Near.step {f w f' w' : Nat → Nat} {e a b : Nat} (N : B.Near D p f w) (he : e < B.graph.length) (ends : B.Ends e a b)
    (lt : B.weight e < f b - f a) (hf : ∀ v, f' v = if v = b then f a + B.weight e else f v) (hw : ∀ v, w' v = if v = b then w a ^^^ B.flips e else w v) :
    B.Near D p f' w' := by
  have h1 := good.one_le e; have h2 := good.two_le e
  have ha : a ≤ B.detectors := by rcases ends with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> assumption
  have hb : b ≤ B.detectors := by rcases ends with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> assumption
  have := N.low b hb
  refine ⟨?_, fun v hv => ?_, fun v hv l => ?_⟩
  · rw [hf, if_neg fun q => by rw [← q, N.root] at lt; omega]; exact N.root
  · rw [hf]; split
    · omega
    · exact N.low v hv
  · rw [hf] at l ⊢; rw [hw]
    by_cases q : v = b
    · subst q; rw [if_pos rfl, if_pos rfl]; exact (N.real a ha (by omega)).on he ends
    · rw [if_neg q] at l ⊢; rw [if_neg q]; exact N.real v hv l

/-- After `j` edges of a round that has started with `f₀`.  `again` says whether a number has changed. -/
structure Passed (B : Board) (δ f₀ f : Nat → Nat) (j again : Nat) : Prop where
  above : ∀ v ≤ B.detectors, δ v ≤ f v
  less : ∀ v ≤ B.detectors, f v ≤ f₀ v
  done : ∀ e < j, ∀ a b, B.Ends e a b → f₀ a = δ a → f b ≤ δ a + B.weight e
  same : again = 0 → (∀ v, f v = f₀ v) ∧ ∀ e < j, ∀ a b, B.Ends e a b → f₀ b ≤ f₀ a + B.weight e
  changed : again ≠ 0 → again = 1 ∧ ∃ e < B.graph.length, ∃ a b, B.Ends e a b ∧ f₀ a + B.weight e < f₀ b

omit good in
theorem Ends.swap {e a b : Nat} (h : B.Ends e a b) : B.Ends e b a := by rcases h with ⟨h, k⟩ | ⟨h, k⟩; exact .inr ⟨k, h⟩; exact .inl ⟨k, h⟩
omit good in
theorem Ends.or {e a b x y : Nat} (h : B.Ends e a b) (k : B.Ends e x y) : (x = a ∧ y = b) ∨ (x = b ∧ y = a) := by
  rcases h with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> rcases k with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> simp

theorem Ends.le {e a b : Nat} (h : B.Ends e a b) : a ≤ B.detectors ∧ b ≤ B.detectors := by
  have h1 := good.one_le e; have h2 := good.two_le e
  rcases h with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> exact ⟨by assumption, by assumption⟩

omit good in
theorem Passed.start {δ f : Nat → Nat} (above : ∀ v ≤ B.detectors, δ v ≤ f v) : B.Passed δ f f 0 0 :=
  ⟨above, fun _ _ => Nat.le_refl _, fun _ h => absurd h (Nat.not_lt_zero _), fun _ => ⟨fun _ => rfl, fun _ h => absurd h (Nat.not_lt_zero _)⟩, fun h => absurd rfl h⟩

/-- An edge that changes nothing. -/
theorem Passed.keep {δ f₀ f : Nat → Nat} {j again a b : Nat} (P : B.Passed δ f₀ f j again) (ends : B.Ends j a b) (le : f a ≤ f b)
    (no : ¬ B.weight j < f b - f a) : B.Passed δ f₀ f (j + 1) again := by
  refine ⟨P.above, P.less, fun e he x y en q => ?_, fun z => ⟨(P.same z).1, fun e he x y en => ?_⟩, P.changed⟩
  · by_cases ej : e = j
    · subst ej
      have hx := en.le.1
      have := P.above x hx; have := P.less x hx
      rcases ends.or en with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> omega
    · exact P.done e (by omega) x y en q
  · by_cases ej : e = j
    · subst ej
      have s := (P.same z).1
      rw [← s, ← s]
      rcases ends.or en with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> omega
    · exact (P.same z).2 e (by omega) x y en

/-- An edge that makes a number less. -/
theorem Passed.step {δ f₀ f f' : Nat → Nat} {j again a b : Nat} (d : B.Far D p δ) (P : B.Passed δ f₀ f j again) (hj : j < B.graph.length)
    (ends : B.Ends j a b) (lt : B.weight j < f b - f a) (hf : ∀ v, f' v = if v = b then f a + B.weight j else f v) : B.Passed δ f₀ f' (j + 1) 1 := by
  have hb := ends.le.2; have ha := ends.le.1
  have low (v : Nat) : f' v ≤ f v := by rw [hf]; split; subst_vars; omega; exact Nat.le_refl _
  have slow : δ b ≤ δ a + B.weight j := by have := d.slow j hj; rcases ends with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> omega
  refine ⟨fun v hv => ?_, fun v hv => Nat.le_trans (low v) (P.less v hv), fun e he x y en q => ?_, fun z => absurd z (by decide), fun _ => ⟨rfl, ?_⟩⟩
  · rw [hf]; split
    · have := P.above a ha; subst_vars; omega
    · exact P.above v hv
  · by_cases ej : e = j
    · subst ej
      have hx := en.le.1
      have := P.above x hx; have := P.less x hx
      rw [hf]
      rcases ends.or en with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rw [if_pos rfl]; omega
      · split <;> omega
    · exact Nat.le_trans (low y) (P.done e (by omega) x y en q)
  · by_cases z : again = 0
    · have s := (P.same z).1
      exact ⟨j, hj, a, b, ends, by rw [← s, ← s]; omega⟩
    · exact (P.changed z).2

/-- How many numbers are too large. -/
noncomputable def wrong (B : Board) (δ f : Nat → Nat) : Nat := Rows.tally fun v : Fin (B.detectors + 1) => f v ≠ δ v

/-- **A round**: either nothing has changed and the numbers are the distances, or fewer numbers are too large. -/
theorem Passed.last {δ f₀ f w₀ : Nat → Nat} {again : Nat} (d : B.Far D p δ) (greatest : ∀ φ, B.Far D p φ → ∀ v ≤ B.detectors, φ v ≤ δ v)
    (N : B.Near D p f₀ w₀) (P : B.Passed δ f₀ f B.graph.length again) :
    (again = 0 ∧ B.Slow f) ∨ (again = 1 ∧ B.wrong δ f < B.wrong δ f₀) := by
  by_cases z : again = 0
  · have s := P.same z
    refine .inl ⟨z, fun e he => ?_⟩
    rw [s.1, s.1]
    exact ⟨s.2 e he _ _ (.inr ⟨rfl, rfl⟩), s.2 e he _ _ (.inl ⟨rfl, rfl⟩)⟩
  · obtain ⟨one, e, he, a, b, en, lt⟩ := P.changed z
    have above (v : Nat) (hv : v ≤ B.detectors) : δ v ≤ f₀ v := Nat.le_trans (P.above v hv) (P.less v hv)
    have some : ∃ v ≤ B.detectors, f₀ v ≠ δ v := by
      refine Classical.byContradiction fun no => ?_
      have all (v : Nat) (hv : v ≤ B.detectors) : f₀ v = δ v := Classical.byContradiction fun q => no ⟨v, hv, q⟩
      rw [all a en.le.1, all b en.le.2] at lt
      have := d.slow e he
      rcases en with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> omega
    obtain ⟨v, hv, no⟩ := some
    obtain ⟨e, he, a, b, en, ra, wb, le⟩ := d.progress greatest above N.low N.root hv no
    refine .inr ⟨one, Rows.tally_lt (a := ⟨b, by have := en.le.2; omega⟩) (fun v q r => q ?_) wb fun q => q ?_⟩
    · have hv : v.val ≤ B.detectors := by omega
      have := P.above v hv; have := P.less v hv; omega
    · have := P.done e he a b en ra; have := P.above b en.le.2
      show f b = δ b; omega

end Board
end DecoderProof.IR.Named
