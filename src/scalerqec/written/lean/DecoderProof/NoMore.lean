import DecoderProof.OneOutside
import DecoderProof.Answered
import DecoderProof.AllSets
/-!
# An answer with no more errors than the ones that happened

`Decoder.Sweeps` is what a sweep after elimination promises for every syndrome `s`: its answer belongs to errors `C` with this syndrome, and `|C| ≤ |T|` for all `T` with this
syndrome that have at most one error outside of the basis.  If this is so for the errors that happen, the answer belongs to no more errors than those: `Decoder.NoMore`.

`Board.sparse` and `Board.thin` are the facts of `OneOutside.lean`, as the kernel of Lean looks at them: all pairs of edges, and the edges at one detector that meet another edge.
They are about the graph alone, not about the program and not about a syndrome.
-/
namespace DecoderProof.IR.Named
open Table BitRows OneTurn
variable {B : Board}

/-- `o` are the edges outside of a basis for the syndrome `s`: each of them has a silent set, with edges of the basis that do not come later in the order after one turn. -/
abbrev Board.Basis (B : Board) (s : Nat) (o : Choice) : Prop := Outside.Silent B s o
/-- At most one edge of `T` is in `o`. -/
def Board.Once (B : Board) (T o : Choice) : Prop :=
  ∀ a, a < B.graph.length → ∀ b, b < B.graph.length → T a = true → T b = true → o a = true → o b = true → a = b

/-- The detectors that two edges have in common. -/
def Board.both (B : Board) (e f : Nat) : List Nat := (B.ends e).filter (B.ends f).contains

/-- `Board.Sparse`, for the kernel -/
def Board.sparse (B : Board) : Bool := (List.range B.graph.length).all fun e => Nat.ble 3 (B.ends e).length &&
  (List.range B.graph.length).all fun f => Nat.beq e f || Nat.ble (B.both e f).length 1

/-- `Board.Thin`, for the kernel: of the edges at `x`, at most two meet `e`, or at most one of these has three detectors. -/
def Board.thin (B : Board) : Bool := ((List.range B.graph.length).all fun e => (List.range B.graph.length).all fun f => Nat.ble (B.ends e).length ((B.ends f).length + 1)) &&
  (List.range B.detectors).all fun x => (List.range B.graph.length).all fun e => (B.ends e).contains x ||
    (Nat.ble ((B.near x).filter fun a => !(B.both e a).isEmpty).length 2 || Nat.ble ((B.near x).filter fun a => Nat.beq (B.ends a).length 3 && !(B.both e a).isEmpty).length 1)

theorem Board.mem_both {d e f : Nat} : d ∈ B.both e f ↔ d ∈ B.ends e ∧ d ∈ B.ends f := by simp [both]

theorem Board.sparse_right (h : B.sparse = true) : B.Sparse := by
  simp only [sparse, List.all_eq_true, List.mem_range, Bool.and_eq_true, Bool.or_eq_true, Nat.ble_eq, Nat.beq_eq] at h
  refine ⟨fun e he => (h e he).1, fun e he f hf ne u hu v hv hu' hv' => Classical.byContradiction fun uv => ?_⟩
  have few := ((h e he).2 f hf).resolve_left ne
  have := not_longer (l₁ := [u, v]) (l₂ := B.both e f) (by simp [uv]) (by simp [mem_both, hu, hv, hu', hv'])
  simp only [List.length_cons, List.length_nil] at this; omega

theorem Board.thin_right [good : B.Good] (h : B.thin = true) : B.Thin := by
  simp only [thin, List.all_eq_true, List.mem_range, Bool.and_eq_true, Bool.or_eq_true, Nat.ble_eq, List.contains_iff_mem] at h
  refine ⟨h.1, fun x e he out a ha b hb c hc xa xb xc ab ac bc a3 b3 ma mb mc => ?_⟩
  have met : ∀ {a}, B.Meet e a → (!(B.both e a).isEmpty) = true := fun ⟨d, h1, h2⟩ => by
    rw [Bool.not_eq_true', List.isEmpty_eq_false_iff_exists_mem]; exact ⟨d, mem_both.2 ⟨h1, h2⟩⟩
  rcases (h.2 x (good.ends_lt xa) e he).resolve_left out with few | few
  · have := not_longer (l₁ := [a, b, c]) (by simp [ab, ac, bc]) (l₂ := (B.near x).filter fun a => !(B.both e a).isEmpty)
      (by simp only [List.mem_cons, List.not_mem_nil, or_false, List.mem_filter, mem_near]; rintro _ (rfl | rfl | rfl) <;> simp only [*, and_self])
    simp only [List.length_cons, List.length_nil] at this; omega
  · have := not_longer (l₁ := [a, b]) (by simp [ab]) (l₂ := (B.near x).filter fun a => Nat.beq (B.ends a).length 3 && !(B.both e a).isEmpty)
      (by simp only [List.mem_cons, List.not_mem_nil, or_false, List.mem_filter, mem_near, Bool.and_eq_true, Nat.beq_eq]; rintro _ (rfl | rfl) <;> simp only [*, and_self])
    simp only [List.length_cons, List.length_nil] at this; omega
end DecoderProof.IR.Named

namespace DecoderProof.IR.Decoder
variable {W : Type} {D : Decoder W} {G : Graph} {P Q : Choice → Prop}

/-- `∀ T, P T: { s = ∂T } ↦ { ∃ C, ∂C = ∂T ∧ c = L(C) ∧ |C| ≤ |T| }`: there is an answer, and it belongs to errors with the same syndrome, not more than those of `T`. -/
def NoMore (D : Decoder W) (G : Graph) (P : Choice → Prop) : Prop :=
  ∀ x, P x → ∀ words, ∃ o, D.Answers (G.syndrome x) words o ∧ ∃ y, G.syndrome y = G.syndrome x ∧ G.observables y = o ∧ G.count y ≤ G.count x

theorem NoMore.mono (h : D.NoMore G P) (le : ∀ x, Q x → P x) : D.NoMore G Q := fun x q => h x (le x q)

open Named (Board)
variable {B : Board}

/-- `{ any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s ∧ |T ∖ B| ≤ 1 → |C| ≤ |T| }`, where `B` is a basis of the elimination for `s`. -/
def Sweeps (D : Decoder W) (B : Board) : Prop := D.Every B.detectors fun s c => ∃ y, B.graph.syndrome y = s ∧ B.graph.observables y = c ∧
  ∃ o, B.Basis s o ∧ ∀ T, B.graph.syndrome T = s → B.Once T o → B.graph.count y ≤ B.graph.count T

/-- **No more errors than those that happened**, if at most one of them is outside of the basis, and there is an answer. -/
theorem Sweeps.noMore [B.Good] (h : D.Sweeps B) (first : ∀ T, P T → ∀ o, B.Basis (B.graph.syndrome T) o → B.Once T o) (answers : D.Answered B.graph P) : D.NoMore B.graph P := by
  intro T p words
  obtain ⟨c, a⟩ := answers T p words
  obtain ⟨y, same, flips, o, basis, least⟩ := h _ (Named.Table.syndrome_low (B := B) T) words c a
  exact ⟨c, a, y, same, flips, least T rfl (first T p o basis)⟩
end DecoderProof.IR.Decoder
