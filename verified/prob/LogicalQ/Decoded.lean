import LogicalQ.Twins
import DecoderProof.Written
/-!
# From the Hoare triple of a decoder to the logical error rate

The program of a decoder in DecoderIR has a derivation of `{the syndrome is the one of T, |T| ≤ t} program {the answer is L(T)}`.  Here this triple becomes
`Corrects`, the only thing that `Twins.lean` asks of a decoder.  Nothing is run.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open DecoderProof DecoderProof.IR

/-- Each part of the list of edges is a choice of edges, and both flip the same. -/
theorem choice_of (G : Graph) {S : List (ℕ × ℕ)} (part : S.Sublist (G.map fun g => (g.dets, g.obs))) :
    ∃ x : DecoderProof.Choice, G.count x = S.length ∧ flippedBy S = (G.syndrome x, G.observables x) := by
  induction G generalizing S with
  | nil => rw [List.map_nil, List.sublist_nil] at part; subst part; exact ⟨fun _ => false, rfl, rfl⟩
  | cons g G ih =>
    have count (x : DecoderProof.Choice) : Graph.count (g :: G) x = (if x 0 then 1 else 0) + Graph.count G fun i => x (i + 1) := by
      simp only [Graph.count, List.length_cons, List.range_succ_eq_map, List.filter_cons, List.filter_map]
      have same : x ∘ Nat.succ = fun i => x (i + 1) := rfl
      split <;> simp only [List.length_cons, List.length_map, same] <;> omega
    rw [List.map_cons] at part
    cases part with
    | cons _ part =>
      obtain ⟨x, h1, h2⟩ := ih part
      refine ⟨fun i => match i with | 0 => false | i + 1 => x i, ?_, ?_⟩
      · rw [count]; simp [h1]
      · rw [h2]; simp [Graph.syndrome, Graph.observables]
    | cons₂ _ part =>
      obtain ⟨x, h1, h2⟩ := ih part
      refine ⟨fun i => match i with | 0 => true | i + 1 => x i, ?_, ?_⟩
      · rw [count, List.length_cons, ← h1]; simp [Nat.add_comm]
      · rw [flippedBy, h2]; simp [Graph.syndrome, Graph.observables]

/-- **The triple is enough.**  For every program: if the rules of Hoare logic derive that after its run the answer is `L(T)`, for each set `T` of at most `t`
edges of the graph with whose syndrome it starts, then the decoder corrects `t` errors. -/
theorem Corrects.of_triple {L : Tabled} (sound : L.sound = true) (sized : L.sized = true) {G : Graph} {t : ℕ}
    (triple : ∀ T : DecoderProof.Choice, G.count T ≤ t → ∀ words,
      Triple (· = L.promising.start (G.syndrome T) words) L.promising.program.sure fun e => e.var 15 = G.observables T) :
    Corrects L.decoder (G.map fun g => (g.dets, g.obs)) t := by
  intro S part few
  obtain ⟨x, h1, h2⟩ := choice_of G part
  have := (Tabled.answers_iff sound sized).1 (L.promising.right_iff.2 triple x (h1.trans_le few) ())
  rw [h2]; exact this

end LogicalQ.Noise
