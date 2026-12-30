import LerProof.SyndromesLaw
import LerProof.Ends
/-!
# Two circuits with the same law

A certificate is about a circuit with gates.  What a program does may be known in another form: as a table with one row for each place of an error,
which lists what the errors at that place flip and how likely they are.  Such a table is a circuit, too, without gates.

`sameLaw` lists for both circuits what the errors flip (`Syndromes.pass`, one pass from the last operation to the first), and compares the two lists.  If they
are the same, every sum over the errors is the same (`Circuit.expect_same`).  So an end for one circuit is an end for the other one:

| theorem | says |
| --- | --- |
| `Circuit.near_same` | how likely it is at most that a correction close to a lightest one flips something else than the errors |
| `Circuit.none_or_other_same`, `Circuit.other_answer_same` | an end that was derived for one circuit, as a sum over the errors of the other one |
-/
namespace LerProof
open DecoderProof

namespace Syndromes

/-- The same faults with another denominator. -/
def times (k : Nat) (S : List Kind) : List Kind := S.map fun c => c.map fun a => (Nat.mul a.1 k, a.2)

theorem mean_times {den k : Nat} (pos : 0 < den) (hk : 0 < k) (S : List Kind) (g : Nat → Rat) : mean (den * k) (times k S) g = mean den S g := by
  induction S with
  | nil => rfl
  | cons c S ih =>
    show after (den * k) (c.map fun a => (Nat.mul a.1 k, a.2)) (mean (den * k) (times k S) g) = after den c (mean den S g)
    rw [ih]; funext v
    rw [after, after, rsum_map]
    refine congrArg _ (rsum_congr fun a _ => congrArg (· * _) ?_)
    have d := Rat.mul_inv_cancel _ (Rat.ne_of_gt (Rat.natCast_pos.2 pos))
    have e := Rat.mul_inv_cancel _ (Rat.ne_of_gt (Rat.natCast_pos.2 (Nat.mul_pos pos hk)))
    show ((a.1 * k : Nat) : Rat) / ((den * k : Nat) : Rat) = _
    rw [Rat.div_def, Rat.div_def]
    rw [Rat.natCast_mul] at e ⊢
    rw [Rat.natCast_mul]
    generalize ((den : Rat) * k)⁻¹ = j at e ⊢
    generalize (den : Rat)⁻¹ = i at d ⊢
    calc (a.1 : Rat) * k * j = a.1 * k * j * (den * i) := by rw [d, Rat.mul_one]
      _ = a.1 * i * (den * k * j) := by grind
      _ = a.1 * i := by rw [e, Rat.mul_one]

end Syndromes

/-- **The check**: the same numbers of detectors and of observables, and the same list of what the errors flip.  The order of the operations does not
matter, and the denominators may differ. -/
noncomputable def sameLaw (C T : Circuit) : Bool :=
  Nat.blt 0 C.den &&! Nat.blt 0 T.den &&! Nat.beq C.detectors.length T.detectors.length &&! Nat.beq C.observables.length T.observables.length &&!
    force (Nat.add C.detectors.length C.observables.length) fun q =>
      Syndromes.pass q C.turns C.ops fun _ _ S => Syndromes.pass q T.turns T.ops fun _ _ S' =>
        (Syndromes.times T.den S).isPerm (Syndromes.times C.den S')

namespace Circuit
variable {C T : Circuit}

private theorem turns_lt (C : Circuit) (i : Nat) : C.turns i < 2 ^ (C.detectors.length + C.observables.length) := by
  have := Tables.parities_lt (fun k => decide (k = i)) (C.detectors ++ C.observables)
  rwa [List.length_append] at this

/-- A sum over the errors, with the detectors and the observables in one number. -/
private theorem expect_seen (C : Circuit) (f : Nat → Nat → Rat) :
    C.expect f = outcome C.den (fun s => (fun v => f (v % 2 ^ C.detectors.length) (v / 2 ^ C.detectors.length)) (C.seen s.m)) C.ops .none := by
  show outcome _ _ _ _ = _
  congr 1; funext s
  have lt := Tables.parities_lt s.m C.detectors
  show _ = f (parities s.m (C.detectors ++ C.observables) % _) (parities s.m (C.detectors ++ C.observables) / _)
  rw [parities_join, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt lt, Nat.add_mul_div_left _ _ (Nat.two_pow_pos _), Nat.div_eq_of_lt lt, Nat.zero_add]

/-- **The list of a circuit is its law**: the detectors are the lower bits of what the errors flip, and the observables the bits above them. -/
theorem expect_mean {k : Nat → Nat → List Syndromes.Kind → Bool}
    (h : Syndromes.pass (C.detectors.length + C.observables.length) C.turns C.ops k = true) :
    ∃ X Z S, (∀ f, C.expect f = Syndromes.mean C.den S (fun v => f (v % 2 ^ C.detectors.length) (v / 2 ^ C.detectors.length)) 0) ∧ k X Z S = true := by
  obtain ⟨X, Z, S, seen, h⟩ := Syndromes.pass_sound C.seen_views (turns_lt C) C.ops h
  have start : C.seen (Sweep.finish C.ops .none).m = 0 := by rw [Sweep.finish_none]; exact C.seen_none
  refine ⟨X, Z, S, fun f => ?_, h⟩
  have law := seen.law C.den (fun v => f (v % 2 ^ C.detectors.length) (v / 2 ^ C.detectors.length)) .none
  rw [start] at law
  rw [expect_seen C]; exact law

/-- **Two circuits with the same list have the same law.** -/
theorem expect_same (h : sameLaw C T = true) (f : Nat → Nat → Rat) : C.expect f = T.expect f := by
  simp only [sameLaw, Syndromes.if_true', Syndromes.force_true, Nat.blt_eq] at h
  obtain ⟨pos, pos', dets, obs, h⟩ := h
  have dets := Nat.eq_of_beq_eq_true dets
  have obs := Nat.eq_of_beq_eq_true obs
  obtain ⟨_, _, S, law, h⟩ := expect_mean h
  obtain ⟨_, _, S', law', h⟩ := expect_mean (C := T) (by rw [← dets, ← obs]; exact h)
  rw [law, law', ← dets, ← Syndromes.mean_times pos pos', Syndromes.mean_perm _ (List.isPerm_iff.1 h), Nat.mul_comm, Syndromes.mean_times pos' pos]

/-- **How likely it is that a correction close to a lightest one flips something else than the errors**: at most the total of a table of chains.
`look s` is what the decoder sees, or anything else with the same detectors in the part.  `G'` has the edges of `G` in the order of the table. -/
theorem Chains.near {G G' : Graph} {part κ : Nat} {U : Rat} (t : C.Chains G' part U κ) (order : G.Perm G') {look : Nat → Nat}
    (same : ∀ s, look s &&& part = s &&& part) :
    C.expect (fun s l => ind (¬ ∀ x, G.Best (look s) x κ → G.observables x = l)) ≤ U := by
  refine Rat.le_trans (t.noise.event_le (B := contains t.chains) fun s l E of not => ?_)
    (Rat.le_trans (t.noise.cover t.chains fun _ h => h) t.table)
  obtain ⟨x, not⟩ := Classical.not_forall.1 not
  obtain ⟨best, other⟩ := Classical.not_imp.1 not
  obtain ⟨z, least, e⟩ := best_perm order best
  have shown := t.shows of
  exact t.covers least (shown.1.trans (same s).symm) fun e' => other (e.trans (e'.symm.trans shown.2))

/-- **The same for the other circuit.** -/
theorem near_same (h : sameLaw C T = true) {G G' : Graph} {part κ : Nat} {U : Rat} (t : C.Chains G' part U κ) (order : G.Perm G') {look : Nat → Nat}
    (same : ∀ s, look s &&& part = s &&& part) :
    T.expect (fun s l => ind (¬ ∀ x, G.Best (look s) x κ → G.observables x = l)) ≤ U := expect_same h _ ▸ t.near order same

/-- **An end about `c = ⊥ ∨ c ≠ L(T)`, as a sum over the errors of the other circuit.**  `look s` is what the decoder sees. -/
theorem none_or_other_same (h : sameLaw C T = true) {X : Experiment} {look : Nat → Nat} (shows : C.Shows X look) {D : Nat → Option Nat} {r : Sign}
    {q : Rat} (d : Derives D X X.noneOrOther r q) : r.Holds (T.expect fun s l => ind (D (look s) ≠ some l)) q := by
  rw [← expect_same h, ← shows.law fun s l => ind (D s ≠ some l)]
  exact d.sound

/-- **An end about `c ≠ ⊥ ∧ c ≠ L(T)`, as a sum over the errors of the other circuit.** -/
theorem other_answer_same (h : sameLaw C T = true) {X : Experiment} {look : Nat → Nat} (shows : C.Shows X look) {D : Nat → Option Nat} {r : Sign}
    {q : Rat} (d : Derives D X X.otherAnswer r q) : r.Holds (T.expect fun s l => ind (D (look s) ≠ none ∧ D (look s) ≠ some l)) q := by
  rw [← expect_same h, ← shows.law fun s l => ind (D s ≠ none ∧ D s ≠ some l)]
  exact d.sound

end Circuit
end LerProof
