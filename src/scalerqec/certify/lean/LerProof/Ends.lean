import LerProof.DerivesCircuit
import LerProof.Chains
import LerProof.Twins
/-!
# The two ends for a circuit

The experiment is `T ← noise ; s := ∂T ; c ← D(s & mask)`: a circuit with its noise, and a decoder that gets the detectors of the mask, for
example those of one basis.  The two ends are derivations of `Derives`.

* **Upper end** (`upper_end`).  The table bounds how likely the errors `T` are whose edges contain a chain (H-sum, and H-weaken for the union
  bound and for the total).  All errors for which some lightest correction does not flip `L(T)` are among them (H-weaken).  For the others, the
  triple `{s} matching {c = ⊥ ∨ c = L(C) for a lightest C with ∂C = s}` leaves `c = ⊥` or `c = L(T)` (H-promise).
* **Lower end** (`lower_end`).  Errors with the same syndrome that flip different observables are twins.  The shares of `Gives` are the premise
  of H-twins, and H-noise says that only the law of `(∂T, L(T))` matters.  Nothing is said about the decoder: `D` is any function from the syndrome
  to an answer or `⊥`, so the end holds for every program.
-/
namespace LerProof
open DecoderProof

/-! ## The upper end -/

/-- Every lightest correction of the syndrome flips what the errors `T` flip. -/
def Experiment.agree (X : Experiment) (G : Graph) (T : X.Error) : Prop := ∀ x, G.Best (X.seen T) x 0 → G.observables x = X.flips T

/-- Some lightest correction of the syndrome flips something else.  This is about the errors, and not about the answer. -/
def Experiment.disagree (X : Experiment) (G : Graph) : X.Event := fun T _ => ¬ X.agree G T

/-- No answer, or the observables of a lightest correction of `s`. -/
def lightestOrNone (G : Graph) (s : Nat) (c : Option Nat) : Prop := c = none ∨ ∃ x, G.Best s x 0 ∧ c = some (G.observables x)

/-- The observables of a lightest correction of `s`: the promise of a decoder that always answers. -/
def lightestAnswer (G : Graph) (s : Nat) (c : Option Nat) : Prop := ∃ x, G.Best s x 0 ∧ c = some (G.observables x)

/-- The program of `matching`, on the graph `G` with `n` detectors, with a proposal of at most `long` edges. -/
def matchingProgram (G : Graph) (n long : Nat) : IR.Decoder (List Nat) :=
  ⟨Checker.program, fun s words => IR.begin (Checker.image G n s (words.take long))⟩

/-- **The promise of `matching`**, one triple about its program for all syndromes and all proposals. -/
theorem matching_promises {G : Graph} {n long : Nat} (ready : Checker.ready G n long = true) :
    Promises (matchingProgram G n long) (· < 2 ^ n) (lightestOrNone G) := matching_spec ready

/-- An experiment about the circuit: the circuit with its noise, or that for a decoder which gets only some of the detectors.  `look` is what it
sees of them. -/
structure Circuit.Shows (C : Circuit) (X : Experiment) (look : Nat → Nat) : Prop where
  law : ∀ g : Nat → Nat → Rat, X.E (fun T => g (X.seen T) (X.flips T)) = C.expect fun s l => g (look s) l
  small : ∀ T, X.seen T < 2 ^ C.detectors.length

theorem Circuit.shows_all {C : Circuit} (proper : C.Proper) : C.Shows (C.withNoise proper) id :=
  ⟨Circuit.withNoise_law proper, fun _ => Nat.mod_lt _ (Nat.two_pow_pos _)⟩

theorem Circuit.shows_only {C : Circuit} (proper : C.Proper) (mask : Nat) : C.Shows ((C.withNoise proper).only mask) (· &&& mask) :=
  ⟨fun g => Circuit.withNoise_law proper fun s l => g (s &&& mask) l, fun _ => Nat.lt_of_le_of_lt Nat.and_le_left (Nat.mod_lt _ (Nat.two_pow_pos _))⟩

section
variable {C : Circuit} {X : Experiment} {look : Nat → Nat} {G G' : Graph} {part n long : Nat} {U : Rat} (t : C.Chains G' part U)
  {propose : Nat → List Nat}

/-- Every set of edges that flips what the errors `T` flip contains a chain of the table. -/
def Circuit.Chains.within (X : Experiment) (T : X.Error) : Prop := marked t.edges t.chains (X.seen T &&& part) (X.flips T)

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

/-- H-sum and H-weaken: how likely a chain of the table is.  First the union bound, and then the total of the table. -/
theorem chain_step (shows : C.Shows X look) (same : ∀ s, look s &&& part = s &&& part) {D : Nat → Option Nat} :
    Derives D X (fun T _ => t.within X T) .le U :=
  .upper (s := .le) nofun (fun _ _ h => h)
    (.upper (s := .eq) nofun (fun _ _ h => h) (.sum (t.within X))
      (Rat.le_trans (le_of_same (shows.law fun s l => ind (marked t.edges t.chains (s &&& part) l))) (by simp only [same]; exact t.marked_le)))
    t.table

/-- If a lightest correction does not flip what the errors flip, the errors contain a chain. -/
theorem Circuit.Chains.within_of (order : G.Perm G') {T : X.Error} (not : ¬ X.agree G T) : t.within X T := by
  obtain ⟨x, not⟩ := Classical.not_forall.1 not
  obtain ⟨best, other⟩ := Classical.not_imp.1 not
  obtain ⟨z, least, same⟩ := best_perm order best
  exact fun E syndrome flips => t.covers least syndrome fun e => other (same.trans (e.symm.trans flips))

include t in
/-- H-weaken: how likely it is that some lightest correction does not flip what the errors flip. -/
theorem table_step (shows : C.Shows X look) (same : ∀ s, look s &&& part = s &&& part) {D : Nat → Option Nat} (order : G.Perm G') :
    Derives D X (X.disagree G) .le U :=
  .upper (s := .le) nofun (fun _ _ not => t.within_of order not) (chain_step t shows same) Rat.le_refl

include t in
/-- **The upper end**, for `matching` on what it sees of the detectors: `ℙ[c ≠ ⊥ ∧ c ≠ L(T)] ≤ U`.  `G'` has the edges of `G` in the order of the
table. -/
theorem upper_end (shows : C.Shows X look) (same : ∀ s, look s &&& part = s &&& part) (order : G.Perm G') (ready : Checker.ready G' n long = true)
    (count : C.detectors.length = n) : Derives (matching G n long propose) X X.otherAnswer .le U :=
  .promise_spec (A := X.agree G) (matching_computes G n long propose) (matching_promises (Checker.ready_perm order ready))
    (fun T _ => count ▸ shows.small T)
    (fun _ same _ is ⟨answer, other⟩ => is.elim answer fun ⟨x, best, e⟩ => other (e.trans (congrArg _ (same x best))))
    (table_step t shows same order)

include t in
/-- **The upper end for every program with such a promise**: if it has an answer, this belongs to a lightest correction. -/
theorem upper_end_of {W : Type} {P : IR.Decoder W} {words : Nat → W} {S : Nat → Prop} {spec : Nat → Option Nat → Prop} {D : Nat → Option Nat}
    (shows : C.Shows X look) (same : ∀ s, look s &&& part = s &&& part) (order : G.Perm G') (is : Computes P words D) (promises : Promises P S spec)
    (says : ∀ s c, spec s c → lightestOrNone G s c) (inside : ∀ T, S (X.seen T)) : Derives D X X.otherAnswer .le U :=
  .promise_spec (A := X.agree G) is promises (fun T _ => inside T)
    (fun _ same c is ⟨answer, other⟩ => (says _ c is).elim answer fun ⟨x, best, e⟩ => other (e.trans (congrArg _ (same x best))))
    (table_step t shows same order)

end

/-! ## The lower end -/

namespace Gives
variable {X : Experiment} {q : Rat} (h : Gives X.E (fun T S => X.seen T = X.seen S ∧ X.flips T ≠ X.flips S) q)

/-- The shares, for the rule H-twins. -/
noncomputable def shares : X.Shares (X.Twin X.noneOrOther) where
  sum := h.choose
  add := h.choose_spec.1
  mono le := h.choose_spec.2.1 _ _ fun T S t => le T S (X.twin_of t.1 t.2)
  own := h.choose_spec.2.2.1

theorem shares_total : q ≤ h.shares.sum fun _ _ => 1 := h.choose_spec.2.2.2

end Gives

/-- What the decoder sees and what the errors flip, with the law of the circuit: here an error is a pair of them. -/
def Circuit.view (C : Circuit) (proper : C.Proper) (look : Nat → Nat) : Experiment where
  Error := Nat × Nat
  E := C.sees look
  one := by unfold sees; rw [← withNoise_law proper]; exact (C.withNoise proper).one
  add f g := by
    unfold sees; rw [← withNoise_law proper, ← withNoise_law proper, ← withNoise_law proper]; exact (C.withNoise proper).add _ _
  mono le := by unfold sees; rw [← withNoise_law proper, ← withNoise_law proper]; exact (C.withNoise proper).mono fun T => le _
  seen := (·.1)
  flips := (·.2)

section
variable {C : Circuit} (proper : C.Proper) {q : Rat} (D : Nat → Option Nat)

/-- H-twins, and then a smaller number. -/
theorem twins_step {look : Nat → Nat} (gives : Gives (C.sees look) Twinned q) :
    Derives D (C.view proper look) (C.view proper look).noneOrOther .ge q :=
  .lower (s := .ge) nofun (fun _ _ h => h) (.pairs (Gives.shares (X := C.view proper look) gives)) (Gives.shares_total (X := C.view proper look) gives)

/-- **The lower end for the detectors of the mask**: `ℙ[c = ⊥ ∨ c ≠ L(T)] ≥ q`, whatever the decoder `D` does with them. -/
theorem lower_end {mask : Nat} (gives : Gives (C.sees (· &&& mask)) Twinned q) :
    Derives D ((C.withNoise proper).only mask) ((C.withNoise proper).only mask).noneOrOther .ge q :=
  .noise (Y := C.view proper (· &&& mask)) (fun g => Circuit.withNoise_law proper fun s l => g (s &&& mask) l) (B := fun _ l c => c ≠ some l)
    (twins_step proper D gives)

/-- **The lower end for all detectors.** -/
theorem lower_end_every (gives : Gives (C.sees id) Twinned q) :
    Derives D (C.withNoise proper) (C.withNoise proper).noneOrOther .ge q :=
  .noise (Y := C.view proper id) (fun g => Circuit.withNoise_law proper g) (B := fun _ l c => c ≠ some l) (twins_step proper D gives)

end
end LerProof
