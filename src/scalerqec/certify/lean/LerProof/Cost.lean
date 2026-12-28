import LerProof.Splits
/-!
# What the rivals of a reading cost

A sequence of marks is the reading of a pattern unless other marks are there that could stand in for a part of it.  `Cost π Φ x`
says that the sequences with the property `Φ` cost at most `x`: there is a list with the edges of each of them, and the
probabilities that all edges of an entry are marked add up to at most `x`.

The rules below build such limits from smaller ones: for a property that is one of two others (`Cost.or`), for single arcs
(`Cost.single`), and for sequences that are an arc and a rest (`Cost.cons`, `Cost.snoc`).  `Rule.Both.calm_cost` is the use: the
probability that both parts of a way are readings.
-/
namespace LerProof
open DecoderProof

private theorem rsum_filter_le {α : Type} (p : α → Bool) {l : List α} {f : α → Rat} (h : ∀ a ∈ l, 0 ≤ f a) :
    rsum (l.filter p) f ≤ rsum l f := by
  induction l with
  | nil => exact Rat.le_refl
  | cons a l ih =>
    have := h a (by simp)
    have := ih fun b hb => h b (by simp [hb])
    rw [List.filter_cons]
    split <;> simp only [rsum_cons] <;> grind

/-- The sequences with the property `Φ` cost at most `x`. -/
def Cost (π : Nat → Rat) (Φ : List Arc → Prop) (x : Rat) : Prop :=
  ∃ 𝓡 : List (List Nat), (∀ G, Φ G → edgesOf G ∈ 𝓡) ∧ rsum 𝓡 (wgt π) ≤ x

namespace Cost
variable {π : Nat → Rat} {Φ Ψ : List Arc → Prop} {x y : Rat}

theorem mono (c : Cost π Ψ x) (sub : ∀ G, Φ G → Ψ G) (le : x ≤ y) : Cost π Φ y := by
  obtain ⟨𝓡, mem, sum⟩ := c
  exact ⟨𝓡, fun G h => mem G (sub G h), Rat.le_trans sum le⟩

/-- Nothing costs nothing. -/
theorem none (h : ∀ G, ¬ Φ G) : Cost π Φ 0 := ⟨[], fun G p => absurd p (h G), Rat.le_refl⟩

theorem or (a : Cost π Φ x) (b : Cost π Ψ y) : Cost π (fun G => Φ G ∨ Ψ G) (x + y) := by
  obtain ⟨𝓡, mem, sum⟩ := a
  obtain ⟨𝓢, mem', sum'⟩ := b
  refine ⟨𝓡 ++ 𝓢, fun G h => List.mem_append.2 (h.imp (mem G) (mem' G)), ?_⟩
  rw [rsum_append]; grind

/-- One of several properties. -/
theorem any {α : Type} {l : List α} {Φ : α → List Arc → Prop} {x : α → Rat} (c : ∀ a ∈ l, Cost π (Φ a) (x a)) :
    Cost π (fun G => ∃ a ∈ l, Φ a G) (rsum l x) := by
  induction l with
  | nil => exact none fun G ⟨a, h, _⟩ => by simp at h
  | cons a l ih =>
    refine ((c a (by simp)).or (ih fun b hb => c b (by simp [hb]))).mono (fun G ⟨b, hb, p⟩ => ?_) Rat.le_refl
    rcases List.mem_cons.1 hb with rfl | hb
    · exact Or.inl p
    · exact Or.inr ⟨b, hb, p⟩

/-- The empty sequence. -/
theorem nil {A : Prop} : Cost π (fun G => G = [] ∧ A) (ind A) := by
  by_cases h : A
  · refine ⟨[[]], fun G p => by rw [p.1]; simp, ?_⟩
    rw [rsum_cons, rsum_nil, ind_true h, wgt, Rat.add_zero]; exact Rat.le_refl
  · rw [ind_false h]; exact none fun G p => h p.2

variable (nonneg : ∀ i, 0 ≤ π i)
include nonneg

/-- An arc and a rest, whose cost may depend on the arc. -/
theorem cons {X : List Arc} {Ψ : Arc → List Arc → Prop} {f : Arc → Rat} (c : ∀ g ∈ X, Cost π (Ψ g) (f g))
    (h : ∀ G, Φ G → ∃ g ∈ X, ∃ G', G = g :: G' ∧ Ψ g G') : Cost π Φ (rsum X fun g => π g.edge * f g) := by
  refine (any (l := X) (Φ := fun g G => ∃ G', G = g :: G' ∧ Ψ g G') fun g hg => ?_).mono h Rat.le_refl
  obtain ⟨𝓡, mem, sum⟩ := c g hg
  refine ⟨𝓡.map (g.edge :: ·), fun G ⟨G', e, p⟩ => by rw [e]; exact List.mem_map.2 ⟨_, mem G' p, rfl⟩, ?_⟩
  rw [rsum_map, rsum_congr fun J _ => show wgt π (g.edge :: J) = π g.edge * wgt π J from rfl, rsum_mul]
  exact Rat.mul_le_mul_of_nonneg_left sum (nonneg _)

/-- A rest and an arc. -/
theorem snoc {X : List Arc} {Ψ : Arc → List Arc → Prop} {f : Arc → Rat} (c : ∀ g ∈ X, Cost π (Ψ g) (f g))
    (h : ∀ G, Φ G → ∃ g ∈ X, ∃ G', G = G' ++ [g] ∧ Ψ g G') : Cost π Φ (rsum X fun g => π g.edge * f g) := by
  refine (any (l := X) (Φ := fun g G => ∃ G', G = G' ++ [g] ∧ Ψ g G') fun g hg => ?_).mono h Rat.le_refl
  obtain ⟨𝓡, mem, sum⟩ := c g hg
  refine ⟨𝓡.map (· ++ [g.edge]), fun G ⟨G', e, p⟩ => by
    rw [e]; exact List.mem_map.2 ⟨_, mem G' p, by simp⟩, ?_⟩
  rw [rsum_map, rsum_congr fun J _ => show wgt π (J ++ [g.edge]) = π g.edge * wgt π J by
    rw [wgt_append, wgt, wgt, Rat.mul_one, Rat.mul_comm], rsum_mul]
  exact Rat.mul_le_mul_of_nonneg_left sum (nonneg _)

/-- Single arcs. -/
theorem single {X : List Arc} (h : ∀ G, Φ G → ∃ g ∈ X, G = [g]) : Cost π Φ (rsum X fun g => π g.edge) := by
  refine (cons nonneg (X := X) (Ψ := fun _ G => G = [] ∧ True) (f := fun _ => ind True) (fun _ _ => nil) fun G p => ?_).mono
    (fun _ p => p) (rsum_le fun g _ => by rw [ind_true trivial, Rat.mul_one]; exact Rat.le_refl)
  obtain ⟨g, hg, e⟩ := h G p
  exact ⟨g, hg, [], e, rfl, trivial⟩

end Cost

namespace Rule
variable {R : Rule}

/-- The arcs `G` are a rival of the sequence `F`: in some window they are at least as good.  They do not use an edge of `B`. -/
def Rival (R : Rule) (F : List Arc) (B : List Nat) (G : List Arc) : Prop :=
  (∃ P M Q h z, R.Window F P M Q h z G) ∧ ∀ g ∈ G, g.edge ∉ B

theorem Seq.nodup (sound : Sound R) {G : List Arc} (s : R.Seq G) : (edgesOf G).Nodup := by
  rw [edgesOf, List.nodup_iff_pairwise_ne, List.pairwise_map]
  refine List.Pairwise.imp_of_mem (fun {a b} ha hb lt e => ?_) s.2
  rcases sound.same a (s.1 a ha) b (s.1 b hb) e with rfl | rfl
  · omega
  · rw [sound.rank] at lt; omega

variable {E : (Choice → Rat) → Rat} {π : Nat → Rat}

/-- **The probability that both parts of a way are readings**: the quiet edges `N` have no mark, and the rivals that avoid them cost
at most `x` for one part and `y` for the other. -/
theorem calm_cost (law : Product E π) (sound : Sound R) {w : SplitWay} (tF : R.Tight w.F) (tA : R.Tight w.A) (sF : R.Seq w.F)
    (sA : R.Seq w.A) {N : List Nat} (nodup : N.Nodup) {x y : Rat} (cF : Cost π (R.Rival w.F (edgesOf w.A ++ N)) x)
    (cA : Cost π (R.Rival w.A (edgesOf w.F ++ N)) y) :
    wgt (fun i => 1 - π i) N * (1 - (x + y)) ≤ E fun y => ind (R.Both w y) := by
  obtain ⟨𝓡, mem, sum⟩ := cF
  obtain ⟨𝓢, mem', sum'⟩ := cA
  let 𝓣 := (𝓡 ++ 𝓢).filter fun J => decide (J.Nodup ∧ ∀ i ∈ J, i ∉ N)
  have covers {F A : List Arc} {𝓠 : List (List Nat)} (sub : ∀ J ∈ 𝓠, J ∈ 𝓡 ++ 𝓢)
      (h : ∀ G, R.Rival F (edgesOf A ++ N) G → edgesOf G ∈ 𝓠) : R.Covers F A N 𝓣 := by
    intro P M Q h' z G win out
    by_cases n : ∃ g ∈ G, g.edge ∈ N
    · exact Or.inl n
    · right
      have avoid : ∀ g ∈ G, g.edge ∉ N := fun g hg hn => n ⟨g, hg, hn⟩
      refine List.mem_filter.2 ⟨sub _ (h G ⟨⟨P, M, Q, h', z, win⟩, fun g hg m => ?_⟩), decide_eq_true ⟨win.seq.nodup sound, ?_⟩⟩
      · exact (List.mem_append.1 m).elim (out g hg) (avoid g hg)
      · intro i hi
        obtain ⟨g, hg, rfl⟩ := List.mem_map.1 hi
        exact avoid g hg
  have key := calm_split law sound tF tA sF sA nodup (𝓡 := 𝓣) (fun J hJ => of_decide_eq_true (List.mem_filter.1 hJ).2)
    (covers (fun J h => by simp [h]) mem) (covers (fun J h => by simp [h]) mem')
  refine Rat.le_trans (Rat.mul_le_mul_of_nonneg_left ?_ (wgt_nonneg (fun i => ?_) N)) key
  · have := rsum_filter_le (fun J => decide (J.Nodup ∧ ∀ i ∈ J, i ∉ N)) fun J (_ : J ∈ 𝓡 ++ 𝓢) => wgt_nonneg law.prob_nonneg J
    rw [rsum_append] at this
    grind
  · have := law.prob_le_one i; grind

end Rule
end LerProof
