import LogicalQ.StepsSum
import LerProof.SyndromesNear
/-!
# Both ends for every decoder that is close to a lightest set

A decoder with rounded weights, or with another order of ties, does not always take a lightest set of edges for the exact weights `ln((1 − P)/P)`.  This page has both ends for every
decoder whose set is at most `δ` heavier, and `Blossom` is one of them:

    { s = ∂T }  c ← D(s)  { c = L(C) }          for a set C with ∂C = ∂T that is at most δ heavier than any other one
    low ≤ ℙ[ L(C) ≠ L(T) for every such C ]
    ℙ[ L(C) ≠ L(T) for some such C ] ≤ high
    ─────────────────────────────────────────────────────
    low ≤ ℙ[ c ≠ L ] ≤ high

The kernel adds up with whole numbers for the weights, `S·ln((1 − P)/P)` rounded.  This is wrong by at most 1/2 for each edge, so it allows for more than `S·δ`.
-/
namespace LogicalQ
open DecoderProof (Graph)
open Noise
variable {n : ℕ}

/-- The same edges with these weights -/
def refined (G : Graph) (l : List ℕ) : Graph := (G.zip l).map fun x => { x.1 with w := x.2 }

theorem refined_syndrome : ∀ {G : Graph} {l : List ℕ}, G.length = l.length → ∀ x, (refined G l).syndrome x = G.syndrome x
  | [], [], _, _ => rfl
  | g :: G, a :: l, h, x => by
    show (if x 0 then g.dets else 0) ^^^ (refined G l).syndrome _ = (if x 0 then g.dets else 0) ^^^ Graph.syndrome G _
    rw [refined_syndrome (by simpa using h)]
theorem refined_observables : ∀ {G : Graph} {l : List ℕ}, G.length = l.length → ∀ x, (refined G l).observables x = G.observables x
  | [], [], _, _ => rfl
  | g :: G, a :: l, h, x => by
    show (if x 0 then g.obs else 0) ^^^ (refined G l).observables _ = (if x 0 then g.obs else 0) ^^^ Graph.observables G _
    rw [refined_observables (by simpa using h)]

/-- The rounded weight of a set is wrong by at most 1/2 for each edge. -/
theorem refined_weight {u : ℕ → ℝ} {S : ℝ} : ∀ {G : Graph} {l : List ℕ} (k : ℕ), G.length = l.length → (∀ e ∈ l.zipIdx k, |(e.1 : ℝ) - S * u e.2| ≤ 1 / 2) → ∀ C : DecoderProof.Choice,
    |((refined G l).weight (fun i => C (k + i)) : ℝ) - S * ((G.zipIdx k).map fun e => if C e.2 then u e.2 else 0).sum| ≤ G.length / 2
  | [], [], _, _, _, _ => by simp [refined, Graph.weight]
  | g :: G, a :: l, k, h, near, C => by
    simp only [List.zipIdx_cons, List.mem_cons, forall_eq_or_imp] at near
    have ih := refined_weight (G := G) (l := l) (k + 1) (by simpa using h) near.2 C
    have shift : (fun i => C (k + (i + 1))) = fun i => C (k + 1 + i) := by funext i; congr 1; omega
    have step : (refined (g :: G) (a :: l)).weight (fun i => C (k + i)) = (if C k then a else 0) + (refined G l).weight fun i => C (k + 1 + i) := by
      rw [← shift]; rfl
    rw [step, List.zipIdx_cons, List.map_cons, List.sum_cons, List.length_cons]
    push_cast
    have one := near.1
    rw [abs_le] at one ih ⊢
    split_ifs <;> constructor <;> linarith [one.1, one.2, ih.1, ih.2]

/-- **From the exact weights to whole numbers** -/
theorem Weighs.Near.whole {w : Weighs} {V : Values} {T : List Fault} {D S κ : ℕ} {δ : ℝ} {d : ℕ → Option ℕ} (near : w.Near V T D δ d) {l : List ℕ}
    (len : w.graph.length = l.length) (round : ∀ e ∈ l.zipIdx, |(e.1 : ℝ) - S * w.exact V T e.2| ≤ 1 / 2) (room : S * δ + w.graph.length ≤ κ) :
    ∀ s < 2 ^ D, ∃ C, (refined w.graph l).Best s C κ ∧ d s = some ((refined w.graph l).observables C) := fun s hs => by
  obtain ⟨C, syndrome, answer, least⟩ := near s hs
  refine ⟨C, ⟨(refined_syndrome len C).trans syndrome, fun C' h => ?_⟩, by rw [refined_observables len, answer]⟩
  have h1 := refined_weight 0 len round C
  have h2 := refined_weight 0 len round C'
  have h3 := mul_le_mul_of_nonneg_left (least C' ((refined_syndrome len C').symm.trans h)) (Nat.cast_nonneg (α := ℝ) S)
  simp only [Nat.zero_add] at h1 h2
  rw [abs_le] at h1 h2
  unfold Weighs.heavy at h3
  rw [mul_add] at h3
  have : ((refined w.graph l).weight C : ℝ) ≤ (refined w.graph l).weight C' + κ := by linarith [h1.2, h2.1]
  exact_mod_cast this

/-- **From whole numbers to the exact weights** -/
theorem Weighs.Near.of {w : Weighs} {V : Values} {T : List Fault} {D S κ : ℕ} {δ : ℝ} {d : ℕ → Option ℕ} {l : List ℕ} (len : w.graph.length = l.length) (pos : 0 < S)
    (round : ∀ e ∈ l.zipIdx, |(e.1 : ℝ) - S * w.exact V T e.2| ≤ 1 / 2) (room : κ + w.graph.length ≤ S * δ)
    (is : ∀ s < 2 ^ D, ∃ C, (refined w.graph l).Best s C κ ∧ d s = some (w.graph.observables C)) : w.Near V T D δ d := fun s hs => by
  obtain ⟨C, ⟨syndrome, least⟩, answer⟩ := is s hs
  refine ⟨C, (refined_syndrome len C).symm.trans syndrome, answer, fun C' h => ?_⟩
  have h1 := refined_weight 0 len round C
  have h2 := refined_weight 0 len round C'
  have h3 : ((refined w.graph l).weight C : ℝ) ≤ (refined w.graph l).weight C' + κ := by exact_mod_cast least C' ((refined_syndrome len C').trans h)
  simp only [Nat.zero_add] at h1 h2
  rw [abs_le] at h1 h2
  have : (0 : ℝ) < S := by exact_mod_cast pos
  refine le_of_mul_le_mul_left ?_ this
  unfold Weighs.heavy
  rw [mul_add]; linarith [h1.1, h2.2]

/-- **From the sum over all syndromes to the assertion, for every decoder close to a lightest set.** -/
theorem Experiment.holds_near (e : Experiment n) (f : Found) {names : Terms} {L m α β den : ℕ} {W M : Shares} {sel : List ℕ} {low high : ℚ} {t : ℝ} {w : Weighs} {δ : Rate}
    {S κ κ' : ℕ} {l : List ℕ} (weighs : e.weighs = some w) (near : w.takes = .near δ) (graph : w.graph = f.graph)
    (same : f.same e = true) (known : f.known e = true) (shared : f.shared e names L m α β W = true)
    (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit)) (each : f.asked.each = true) (one : f.asked.parts.length = 1)
    (lightest : e.Lightest f.graph f.asked.bits.length) (small : ((refined w.graph l).all fun g => decide (g.obs < 2)) = true)
    (fitted : w.fits den f.asked.bits.length W M = true) (sharp : Weighs.sharp den M S l = true) (len : w.graph.length = l.length) (pos : 0 < S)
    (sum : LerProof.Syndromes.Near (asCircuit den f.asked.bits.length f.asked.parts.length W) sel (refined w.graph l) κ low high)
    (close : ∀ s x, f.graph.Best s x 0 → (refined w.graph l).Best s x κ')
    (room : ∀ V, e.InRange V → κ' + w.graph.length ≤ S * δ.at (e.noise.values V) ∧ S * δ.at (e.noise.values V) + w.graph.length ≤ κ)
    (h0 : 0 ≤ t) (h1 : t ≤ α / β) (unit : den * t = L) (value : ∀ V, e.InRange V → names.Right (e.noise.values V) t)
    (ends : ∀ V, e.InRange V → ∀ b ∈ e.ends, b.1 = .ge ∧ b.2.at V ≤ low ∨ b.1 = .le ∧ high ≤ b.2.at V)
    (right : e.Right := by exact Experiment.right_none rfl) : e.Holds := by
  refine e.holds_shared f same known shared fits h0 h1 unit value (right := right) (fun V inside T is decoder hd b hb => ?_) (weighs := fun w' hw V inside T is => ?_)
  · obtain ⟨-, round⟩ := Weighs.fitted fitted is (value V inside) h0 h1 unit
    rw [Experiment.About, weighs] at hd
    simp only [Weighs.About, near] at hd
    obtain ⟨least, most⟩ := ends_of each one sum.proper asCircuit_detectors (asCircuit_observables.trans one) small (sum.lower id fun _ => rfl) (sum.upper id fun _ => rfl)
      (hd.whole len (round sharp) (room V inside).2)
    obtain ⟨s, q⟩ := b
    rcases ends V inside _ hb with ⟨rfl, h⟩ | ⟨rfl, h⟩
    · exact h.trans (by exact_mod_cast least)
    · exact le_trans (by exact_mod_cast most) h
  · obtain rfl : w = w' := Option.some.inj (weighs.symm.trans hw)
    obtain ⟨whole, round⟩ := Weighs.fitted fitted is (value V inside) h0 h1 unit
    rw [Weighs.Right, near]
    refine ⟨whole, .of len pos (round sharp) (room V inside).1 fun s hs => ?_⟩
    obtain ⟨C, best, answer⟩ := lightest s hs
    exact ⟨C, close s C best, by rw [answer, graph]⟩

end LogicalQ
