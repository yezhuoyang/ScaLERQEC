import DecoderProof.Graph
/-!
# A decoder that is given the detectors of one basis only

The matching graph of a surface code falls apart: no edge joins a check of one basis to a check of the other, and only one of the
two parts can flip the observable.  `onlyOn m D` is the decoder `D` that gets the detectors in the mask `m`, and never sees
another one.  So it reads one basis by definition, and if `D` answers with lightest corrections, then so does `onlyOn m D`, for the
whole graph.
-/
namespace LerProof
open DecoderProof

/-- The decoder `D`, which is given the detectors in the mask `m` only. -/
def onlyOn (m : Nat) (D : Nat → Nat) (s : Nat) : Nat := D (s &&& m)

theorem onlyOn_reads (m : Nat) (D : Nat → Nat) (s : Nat) : onlyOn m D s = onlyOn m D (s &&& m) := by
  simp only [onlyOn, Nat.and_assoc, Nat.and_self]

/-- Every edge either has all its detectors in `m`, or none of them, and then it flips no observable. -/
def fallsApart (G : Graph) (m : Nat) : Bool :=
  G.all fun g => (g.dets &&& m).beq g.dets || ((g.dets &&& m).beq 0 && g.obs.beq 0)

/-- The edges in `m` from `x`, the others from `y`. -/
private def mix (m : Nat) : Graph → Choice → Choice → Choice
  | [], x, _ => x
  | g :: G, x, y => cons (if (g.dets &&& m).beq g.dets then x 0 else y 0) (mix m G (fun i => x (i + 1)) fun i => y (i + 1))

private def inside (m : Nat) : Graph → Choice → Nat
  | [], _ => 0
  | g :: G, x => (if (g.dets &&& m).beq g.dets && x 0 then g.w else 0) + inside m G fun i => x (i + 1)

private def outside (m : Nat) : Graph → Choice → Nat
  | [], _ => 0
  | g :: G, x => (if !(g.dets &&& m).beq g.dets && x 0 then g.w else 0) + outside m G fun i => x (i + 1)

private theorem weight_split (m : Nat) (G : Graph) (x : Choice) : G.weight x = inside m G x + outside m G x := by
  induction G generalizing x with
  | nil => rfl
  | cons g G ih =>
    simp only [Graph.weight, inside, outside, ih]
    cases (g.dets &&& m).beq g.dets <;> cases x 0 <;> simp <;> omega

private theorem weight_mix (m : Nat) (G : Graph) (x y : Choice) : G.weight (mix m G x y) = inside m G x + outside m G y := by
  induction G generalizing x y with
  | nil => rfl
  | cons g G ih =>
    have tail : (fun i => mix m (g :: G) x y (i + 1)) = mix m G (fun i => x (i + 1)) fun i => y (i + 1) := rfl
    have head : mix m (g :: G) x y 0 = if (g.dets &&& m).beq g.dets then x 0 else y 0 := rfl
    simp only [Graph.weight, inside, outside, tail, head, ih]
    cases (g.dets &&& m).beq g.dets <;> cases x 0 <;> cases y 0 <;> simp <;> omega

private theorem syndrome_mix {m : Nat} {G : Graph} (h : fallsApart G m = true) (x y : Choice) :
    G.syndrome (mix m G x y) = (G.syndrome x &&& m) ^^^ (G.syndrome y ^^^ (G.syndrome y &&& m)) := by
  induction G generalizing x y with
  | nil => simp [Graph.syndrome]
  | cons g G ih =>
    simp only [fallsApart, List.all_cons, Bool.and_eq_true] at h
    have tail : (fun i => mix m (g :: G) x y (i + 1)) = mix m G (fun i => x (i + 1)) fun i => y (i + 1) := rfl
    have head : mix m (g :: G) x y 0 = if (g.dets &&& m).beq g.dets then x 0 else y 0 := rfl
    have ih := ih h.2 (fun i => x (i + 1)) fun i => y (i + 1)
    simp only [Graph.syndrome, tail, head, ih]
    generalize Graph.syndrome G (fun i => x (i + 1)) = a
    generalize Graph.syndrome G (fun i => y (i + 1)) = b
    have h := h.1
    generalize g.dets = d at h ⊢
    apply Nat.eq_of_testBit_eq
    intro i
    cases e : (d &&& m).beq d
    · have z : d &&& m = 0 := by
        rw [e] at h; simp only [Bool.false_or, Bool.and_eq_true] at h; exact Nat.eq_of_beq_eq_true h.1
      have z := congrArg (·.testBit i) z
      simp only [Nat.testBit_and, Nat.zero_testBit] at z
      cases x 0 <;> cases y 0 <;> simp only [Nat.testBit_xor, Nat.testBit_and, Nat.zero_testBit, if_true, Bool.false_eq_true, if_false] <;>
        revert z <;> cases d.testBit i <;> cases m.testBit i <;> cases a.testBit i <;> cases b.testBit i <;> simp
    · have z := congrArg (·.testBit i) (Nat.eq_of_beq_eq_true e)
      simp only [Nat.testBit_and] at z
      cases x 0 <;> cases y 0 <;> simp only [Nat.testBit_xor, Nat.testBit_and, Nat.zero_testBit, if_true, Bool.false_eq_true, if_false] <;>
        revert z <;> cases d.testBit i <;> cases m.testBit i <;> cases a.testBit i <;> cases b.testBit i <;> simp

private theorem observables_mix {m : Nat} {G : Graph} (h : fallsApart G m = true) (x y : Choice) :
    G.observables (mix m G x y) = G.observables x := by
  induction G generalizing x y with
  | nil => rfl
  | cons g G ih =>
    simp only [fallsApart, List.all_cons, Bool.and_eq_true] at h
    have tail : (fun i => mix m (g :: G) x y (i + 1)) = mix m G (fun i => x (i + 1)) fun i => y (i + 1) := rfl
    have head : mix m (g :: G) x y 0 = if (g.dets &&& m).beq g.dets then x 0 else y 0 := rfl
    simp only [Graph.observables, tail, head, ih h.2 (fun i => x (i + 1)) fun i => y (i + 1)]
    cases e : (g.dets &&& m).beq g.dets
    · have z : g.obs = 0 := by
        have h := h.1
        rw [e] at h; simp only [Bool.false_or, Bool.and_eq_true] at h; exact Nat.eq_of_beq_eq_true h.2
      simp [z]
    · rfl

/-- **A lightest correction on one basis is one for the whole graph**, because the other part of the graph does not flip the observable. -/
theorem onlyOn_minWeight {G : Graph} {m : Nat} (apart : fallsApart G m = true) {D : Nat → Nat} (h : MinWeight G D) :
    MinWeight G (onlyOn m D) := by
  rintro s ⟨x, hx⟩
  obtain ⟨b, ⟨hb, best⟩, _⟩ := h s ⟨x, hx⟩
  have quiet_syndrome : G.syndrome quiet = 0 := by rw [Graph.syndrome_eq, pick_quiet]
  obtain ⟨y, ⟨hy, light⟩, answer⟩ := h (s &&& m) ⟨mix m G x quiet, by rw [syndrome_mix apart, hx, quiet_syndrome]; simp⟩
  refine ⟨mix m G y b, ⟨?_, fun z hz => ?_⟩, by rw [observables_mix apart, answer]; rfl⟩
  · rw [syndrome_mix apart, hy, hb, Nat.and_assoc, Nat.and_self]
    apply Nat.eq_of_testBit_eq; intro i
    simp only [Nat.testBit_xor, Nat.testBit_and]
    cases s.testBit i <;> cases m.testBit i <;> rfl
  · have first := light (mix m G z y) (by
      rw [syndrome_mix apart, hz, hy, Nat.and_assoc, Nat.and_self, Nat.xor_self, Nat.xor_zero])
    have second := best (mix m G b z) (by
      rw [syndrome_mix apart, hz, hb]
      apply Nat.eq_of_testBit_eq; intro i
      simp only [Nat.testBit_xor, Nat.testBit_and]
      cases s.testBit i <;> cases m.testBit i <;> rfl)
    rw [weight_mix, weight_split m G] at first second
    rw [weight_mix, weight_split m G z]
    omega

end LerProof
