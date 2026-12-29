import LerProof.EveryCurve
/-!
# The curve of a memory for every decoder that answers with a lightest set

`memory_curve` is about the program `matching`.  Its proof only needs that the answer comes from a lightest set of edges, for the weights `W`.  So the same end holds for
every such decoder, whatever it does when several sets are lightest: `memory_curve_lightest`.  `memory_curve_both` has both ends, and in the form of an event about one bit, as a
program asks for it: the answer is there, and its bit 0 is that of the flips.
-/
namespace LerProof
open DecoderProof
namespace Memory
variable {d r a b : Nat}

/-- The errors show the same if the edges have other weights. -/
private theorem same_marks {l : List Nat} {f f' : Nat → Edge} (h : ∀ i, (f i).dets = (f' i).dets ∧ (f i).obs = (f' i).obs) :
    ∀ y, Graph.syndrome (l.map f) y = Graph.syndrome (l.map f') y ∧ Graph.observables (l.map f) y = Graph.observables (l.map f') y := by
  induction l with
  | nil => exact fun _ => ⟨rfl, rfl⟩
  | cons i l ih =>
    intro y
    simp only [List.map_cons, Graph.syndrome, Graph.observables, h i, ih, and_self]

/-- **The decoder answers with a lightest set of edges**, wherever there is one.  It says nothing about which one, if there are several. -/
def Lightest (G : Graph) (D : Nat → Option Nat) : Prop := ∀ s, Reaches G s → ∃ x, G.Best s x ∧ D s = some (G.observables x)

open Classical in
/-- There is such a decoder for every graph. -/
theorem Lightest.exists (G : Graph) : ∃ D, Lightest G D :=
  ⟨fun s => if h : Reaches G s then some (G.observables (G.exists_best h).choose) else none, fun _ h => ⟨_, (G.exists_best h).choose_spec, dif_pos h⟩⟩

/-- How often such a decoder answers another value than the errors flip, for any weights. -/
theorem lightest_end {w : Nat → Nat} (odd : d % 2 = 1) (hd : 2 ≤ d) (hr : 1 ≤ r) (pos : 0 < b) (small : a ≤ b) {q : Rat}
    (bound : (memory_coupling odd hd hr pos small).Pr (Net.Bad { net d r with w := w } 0) ≤ q)
    {D : Nat → Option Nat} (hD : Lightest (Net.graph { net d r with w := w }) D) :
    ((memory d r a b).expect fun s l => ind (D s ≠ some l)) ≤ q := by
  refine Rat.le_trans ((memory_coupling odd hd hr pos small).event_le fun s l y ⟨hs, hl⟩ h => ?_) bound
  have marks := same_marks (l := List.range (net d r).m) (f := fun i => ({ w := (net d r).w i, D := [(net d r).u i, (net d r).v i].filter (· < (net d r).n), L := if (net d r).inc i (net d r).near then [0] else [] } : Edge)) (f' := fun i => ({ w := w i, D := [(net d r).u i, (net d r).v i].filter (· < (net d r).n), L := if (net d r).inc i (net d r).near then [0] else [] } : Edge)) (fun _ => ⟨rfl, rfl⟩) y
  obtain ⟨x, best, e⟩ := hD s ⟨y, (hs.trans marks.1).symm⟩
  have fails : Ambiguous (Net.graph { net d r with w := w }) 0 s l := ⟨x, best, fun h' => h (e.trans (congrArg some h'))⟩
  exact ambiguous_bad (Net.names (N := { net d r with w := w })) y ((hs.trans marks.1) ▸ (hl.trans marks.2) ▸ fails)

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl
private theorem one_pow_ (n : Nat) : (1 : Rat) ^ n = 1 := by
  induction n with
  | zero => exact Rat.pow_zero _
  | succ n ih => rw [Rat.pow_succ, ih, Rat.mul_one]
end Memory

/-- **A memory of the rotated surface code with the noise SD6: one curve for every decoder that answers with a lightest set of edges**, for the weights `W`.  The numbers are
those of `memory_curve`, and here the number of rounds has no upper end, because no program has to fit into its memory. -/
theorem memory_curve_lightest {W : Memory.Weights} {d : Nat} {E : Memory.Reach} {p₀ : Rat} {as : List Rat}
    (H : Memory.Counted W d E (Memory.Curve E.errors ((d + 1) / 2) (((E.den : Rat) / E.num) ^ W.top) p₀ as) = true) (r a b : Nat)
    (odd : d % 2 = 1) (hd : 3 ≤ d) (hr : 1 ≤ r) (pos : 0 < b) (small : a ≤ b) (top : 0 < p₀) (low : (a : Rat) / b ≤ p₀)
    {D : Nat → Option Nat} (hD : Memory.Lightest (Memory.heavy W d r).graph D) :
    ((memory d r a b).expect fun s l => ind (D s ≠ some l)) ≤ (r + 1) * ((a / b) ^ ((d + 1) / 2) * Memory.poly as (a / b)) := by
  refine Memory.lightest_end (w := fun i => W.weight d ((Memory.steps d r).getD i default)) odd (by omega) hr pos small ?_ hD
  have numbers {p₀ c : Rat} (F : Memory.Fits W d E p₀ c = true) (low : (a : Rat) / b ≤ p₀) := Memory.net_numbers F odd hd r (ratio_nonneg a b) low
    fun 𝓕 _ hA => (Memory.memory_coupling odd (by omega) hr pos small).cover 𝓕 hA
  have half : (d + 1) / 2 = (d + 1) / 2 - 1 + 1 := by omega
  by_cases zero : (a : Rat) / b = 0
  · have h := numbers (Memory.curve_fits H top Rat.le_refl) low
    have none : ((0 : Rat) / p₀) ^ ((d + 1) / 2) = 0 := by rw [half, Rat.pow_succ, Rat.div_def, Rat.zero_mul, Rat.mul_zero]
    have none' : (0 : Rat) ^ ((d + 1) / 2) = 0 := by rw [half, Rat.pow_succ, Rat.mul_zero]
    exact Rat.le_trans h (Memory.le_of_same (by rw [zero, none, none', Rat.zero_mul, Rat.mul_zero, Rat.mul_zero]))
  · have p₀' : 0 < (a : Rat) / b := by have := ratio_nonneg a b; grind
    have h := numbers (Memory.curve_fits H p₀' low) Rat.le_refl
    have one : ((a : Rat) / b / (a / b)) ^ ((d + 1) / 2) = 1 := by
      rw [Rat.div_def, Rat.mul_inv_cancel _ zero, show (1 : Rat) ^ ((d + 1) / 2) = 1 from Memory.one_pow_ _]
    exact Rat.le_trans h (Memory.le_of_same (by rw [one, Rat.mul_one]))

/-- The answer is not there, or its bit 0 is another one. -/
def otherBit (l : Nat) : Option Nat → Bool
  | none => true
  | some c => l.testBit 0 ^^ c.testBit 0

/-- **Both ends for every number of rounds and every `p`**, for every decoder that answers with a lightest set of edges.  The lower end holds for every decoder at all. -/
theorem memory_curve_both {W : Memory.Weights} {d s m n : Nat} {E : Memory.Reach} {p₀ u v : Rat} {as : List Rat}
    (H : Memory.Counted W d E (Memory.Curve E.errors ((d + 1) / 2) (((E.den : Rat) / E.num) ^ W.top) p₀ as) = true)
    (H' : Memory.Ways.Windowed d s (Memory.Ways.Least d m n u v p₀) = true) (r a b : Nat)
    (odd : d % 2 = 1) (hd : 3 ≤ d) (hr : 1 ≤ r) (pos : 0 < b) (small : a ≤ b) (top : 0 < p₀) (low : (a : Rat) / b ≤ p₀)
    {D : Nat → Option Nat} (hD : Memory.Lightest (Memory.heavy W d r).graph D) :
    (1 - (1 - 2 * Memory.Ways.least ((d + 1) / 2) m n u v (a / b)) ^ ((r + 1) / (s + 1))) / 2 ≤ ((memory d r a b).expect fun x l => if otherBit l (D x) then 1 else 0) ∧
      ((memory d r a b).expect fun x l => if otherBit l (D x) then 1 else 0) ≤ (r + 1) * ((a / b) ^ ((d + 1) / 2) * Memory.poly as (a / b)) := by
  have proper := Memory.memory_proper (r := r) (a := a) odd (by omega) hr pos small
  have mono {f g : Nat → Nat → Rat} (le : ∀ x l, l < 2 → f x l ≤ g x l) : (memory d r a b).expect f ≤ (memory d r a b).expect g := by
    rw [Circuit.expect_eq, Circuit.expect_eq]
    exact Cmd.E_mono proper.fair (fun q => le _ _ (Tables.parities_lt _ (memory d r a b).observables)) _
  refine ⟨?_, Rat.le_trans (mono fun x l _ => ?_) (memory_curve_lightest H r a b odd hd hr pos small top low hD)⟩
  · have least := (memory_curve_least H' r a b odd hd hr pos small top low fun x => (D x).map (· % 2)).sound
    have same := Circuit.risk_eq proper (fun x => (D x).map (· % 2)) fun _ l c => c ≠ some l
    refine Rat.le_trans least (Rat.le_trans (Memory.le_of_same same) (mono fun x l lt => ?_))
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
  · split
    · rename_i h
      refine Memory.le_of_same (ind_true fun e => ?_).symm
      rw [e, otherBit, Bool.xor_self] at h; cases h
    · exact ind_nonneg _
end LerProof
