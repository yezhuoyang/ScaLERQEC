import LogicalQ.StepsGiven
/-!
# Exactly `k` errors, if the smallest sets that no check sees have `2·k`

For larger codes the kernel cannot count all syndromes, as `StepsShares.lean` does.  For the first `k` it does not have to.  `z` ranges over the smallest sets of errors that no check sees and that
flip a logical operator, and they have `2·k` errors.  If the event happens for a set `T` of `k` errors, the answer is `L(C)` for another set `C` of `k` errors, and `T ⊕ C` is one of the `z`.
So `T` is half of a `z`, and these halves are in families with one syndrome.  A decoder gives one answer for a family, so the event happens for all of its sets but one:

`ℙ[ E | |T| = k ] = Σ (|F| − 1) / C(n, k)`, for every decoder that takes a smallest set.

The rules are those of `StepsFewest.lean`: H-search (all `z`, and their halves), H-twins (at least), H-groups (at most).
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open DecoderProof (Graph)
open BySyndrome

variable {D K h₁ h₂ a b : ℕ} {G : Graph} {Z₁ Z₂ : List ℕ} {u : ℝ} {T : Happened} {c : ℕ}

/-- **A smallest set flips the same as `T`, or at least half of some `z` is in `T`.** -/
theorem BySyndrome.Smallest.tie (dets : ∀ e ∈ G, e.dets < 2 ^ D) (S : Small G (2 * K) h₁ h₂ a b Z₁ Z₂) (hT : Possible (same u (single (outputs G D))) T) (few : T.count ≤ K)
    (h : Smallest G (T.syndrome D) c) : c = T.logical D ∨ ∃ z ∈ Z₁ ++ Z₂, Tie G D z ⟨T, some c⟩ := by
  have len : (outputs G D).length = G.length := List.length_map _
  have flips := hT.flips
  have ⟨h1, h2⟩ := outputs_flip (x := T.at) dets
  have syndrome : T.syndrome D = G.syndrome T.at := by rw [Happened.syndrome, flips, h1]
  have logical : T.logical D = G.observables T.at := by rw [Happened.logical, flips, h2]
  have count : many G.length T.at = T.count := by rw [hT.count, len]
  obtain ⟨y, same', obs, least⟩ := h
  have least := least T.at syndrome.symm
  rw [count_size, count_size] at least
  obtain ⟨s1, s2⟩ := size_xor (n := G.length) (x := y) (z := T.at)
  refine or_iff_not_imp_left.2 fun other => ?_
  have closed : G.syndrome (fun i => y i ^^ T.at i) = 0 := by rw [Graph.syndrome_xor, same', syndrome, Nat.xor_self]
  have flip : c = G.observables T.at ^^^ G.observables (fun i => y i ^^ T.at i) := by
    rw [Graph.observables_xor, obs, Nat.xor_comm c, ← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]
  have ne : G.observables (fun i => y i ^^ T.at i) ≠ 0 := fun h => other (by rw [flip, h, Nat.xor_zero, ← logical])
  obtain ⟨z, hz, same⟩ := S.all _ closed ne (by omega)
  have obs' : G.observables z.testBit = G.observables (fun i => y i ^^ T.at i) := by
    rw [← (outputs_flip (x := z.testBit) dets).2, ← (outputs_flip (x := fun i => y i ^^ T.at i) dets).2, flipsAt_congr fun j hj => same j (by rwa [len] at hj)]
  refine ⟨z, hz, ?_, by show some _ = some _; rw [logical, obs', ← flip]⟩
  have e1 : many G.length z.testBit = many G.length (fun i => y i ^^ T.at i) := size_congr same
  have e2 : T.hits z.testBit = many G.length fun i => (y i ^^ T.at i) && T.at i := by
    rw [hT.hits, len]
    exact size_congr fun j hj => by rw [same j hj, Bool.and_comm]
  show middle G.length z ≤ T.hits z.testBit
  rw [middle, e1, e2]; omega

variable {X : Type} {C : DecoderProof.IR.Decoder X} {words : X} {t : Alike} {Z : List (List (ℕ × ℕ))}

/-- If the event happens for `k` errors, they are in the table. -/
theorem in_halves (dets : ∀ e ∈ G, e.dets < 2 ^ D) (S : Small G (2 * K) h₁ h₂ a b (Z.map bitsOf) Z₂) (halves : t.halves G.length h₁ Z = true) (less : h₁ < h₂) (few : h₁ ≤ K)
    (hT : Possible (same u (single (outputs G D))) T) (size : T.count = h₁) (h : Smallest G (T.syndrome D) c) :
    c = T.logical D ∨ T ∈ t.numbers.map (fromBits (outputs G D)) := by
  have len : (outputs G D).length = G.length := List.length_map _
  refine (Smallest.tie dets S hT (size.trans_le few) h).imp_right fun ⟨z, hz, half, _⟩ => ?_
  have most : T.hits z.testBit ≤ T.count := List.countP_le_length
  rcases List.mem_append.1 hz with hz' | hz'
  · obtain ⟨z', hz'', rfl⟩ := List.mem_map.1 hz'
    have m : middle G.length (bitsOf z') = h₁ := by rw [middle, (S.first _ hz').2.2, Nat.mul_div_cancel_left _ (by decide)]
    exact Alike.halves_right (by rwa [len]) hz'' hT size (m ▸ half)
  · have m : middle G.length z = h₂ := by rw [middle, (S.second z hz').2.2, Nat.mul_div_cancel_left _ (by decide)]
    have half : middle G.length z ≤ T.hits z.testBit := half
    omega

/-- **H-twins**: for every decoder, all sets of a family but one, and each has `k` errors -/
theorem Derives.halves_least (fits : t.fits (outputs G D) D h₁ 0 (2 ^ D) = true) (hu : 0 ≤ u) (le : u ≤ 1) {B : Run → Prop}
    (twin : ∀ T S, Possible (same u (single (outputs G D))) T → Possible (same u (single (outputs G D))) S → T.logical D ≠ S.logical D → ∀ c, B ⟨T, c⟩ ∨ B ⟨S, c⟩) :
    Derives (same u (single (outputs G D))) D C words (fun r => B r ∧ r.errors.count = h₁) .ge (t.total (· - 1) * (u ^ h₁ * (1 - u) ^ (G.length - h₁))) := by
  have len : (outputs G D).length = G.length := List.length_map _
  rw [← len]
  refine .alike fits hu le (· - 1) fun y hy => .inl fun c => ?_
  rw [← List.length_map (as := y.2) fun e => fromBits (outputs G D) e.2]
  refine howMany_twins (List.pairwise_map.2 ?_)
  obtain ⟨-, -, -, h⟩ := (Alike.fits_right fits).1 y hy
  refine (alikeIn_right h).2.imp_of_mem fun {a b} ha hb less => ?_
  obtain ⟨-, a1, -, a2⟩ := Alike.member fits hy ha
  obtain ⟨-, b1, -, b2⟩ := Alike.member fits hy hb
  exact (twin _ _ fromBits_possible fromBits_possible (by rw [a2, b2]; omega) c).imp (⟨·, fromBits_count.trans a1⟩) (⟨·, fromBits_count.trans b1⟩)

/-- **H-groups**: with a smallest set, one set of each family is not lost, and no set of `k` errors outside of the families is -/
theorem Derives.halves_most (answer : ∀ T, Possible (same u (single (outputs G D))) T → T.count = h₁ → Answer D C words T (Smallest G (T.syndrome D)))
    (dets : ∀ e ∈ G, e.dets < 2 ^ D) (S : Small G (2 * K) h₁ h₂ a b (Z.map bitsOf) Z₂) (fits : t.fits (outputs G D) D h₁ 0 (2 ^ D) = true) (halves : t.halves G.length h₁ Z = true)
    (less : h₁ < h₂) (few : h₁ ≤ K) (hu : 0 ≤ u) (le : u ≤ 1) {B : Run → Prop} (same' : ∀ T c, c = T.logical D → ¬ B ⟨T, some c⟩) :
    Derives (same u (single (outputs G D))) D C words (fun r => B r ∧ r.errors.count = h₁) .le (t.total (· - 1) * (u ^ h₁ * (1 - u) ^ (G.length - h₁))) := by
  classical
  have len : (outputs G D).length = G.length := List.length_map _
  have one : Derives (same u (single (outputs G D))) D C words (fun r => r.errors ∈ t.numbers.map (fromBits (outputs G D)) ∧ ¬ B r) .ge
      (t.total (fun _ => 1) * (u ^ h₁ * (1 - u) ^ ((outputs G D).length - h₁))) := by
    refine .alike fits hu le _ fun y hy => .inr ?_
    obtain ⟨e, Y, hY⟩ := List.exists_cons_of_ne_nil ((Alike.fits_right fits).1 y hy).2.2.1
    have he : e ∈ y.2 := by simp [hY]
    obtain ⟨-, size, syndrome, -⟩ := Alike.member fits hy he
    have can : Possible (same u (single (outputs G D))) (fromBits (outputs G D) e.2) := fromBits_possible
    have size : (fromBits (outputs G D) e.2).count = h₁ := fromBits_count.trans size
    refine ⟨_, List.mem_map_of_mem he, (answer _ can size).weaken fun c h => ?_⟩
    suffices ∃ e' ∈ y.2, c = (fromBits (outputs G D) e'.2).logical D by
      obtain ⟨e', he', is⟩ := this
      refine Nat.succ_le_of_lt (List.countP_pos_iff.2 ⟨_, List.mem_map_of_mem he', ?_⟩)
      simp only [decide_eq_true_eq]
      exact ⟨List.mem_map_of_mem (List.mem_flatMap.2 ⟨y, hy, List.mem_map_of_mem he'⟩), same' _ _ is⟩
    rcases Smallest.tie dets S can (size.trans_le few) h with h | ⟨z, hz, half, out⟩
    · exact ⟨e, he, h⟩
    have out : c = _ := Option.some.inj out
    have most : (fromBits (outputs G D) e.2).hits z.testBit ≤ (fromBits (outputs G D) e.2).count := List.countP_le_length
    rcases List.mem_append.1 hz with hz' | hz'
    · obtain ⟨z', hz'', rfl⟩ := List.mem_map.1 hz'
      obtain ⟨closed, -, even⟩ := S.first _ hz'
      have flips : flipsAt (outputs G D) (bitsOf z').testBit = 2 ^ D * G.observables (bitsOf z').testBit := by
        have ⟨h1, h2⟩ := outputs_flip (x := (bitsOf z').testBit) dets
        have := Nat.mod_add_div (flipsAt (outputs G D) (bitsOf z').testBit) (2 ^ D)
        rw [h1, h2, closed, Nat.zero_add] at this; exact this.symm
      obtain ⟨can', s', l', hits, count⟩ := turned_right flips (by rwa [len]) can
      have half : h₁ ≤ (fromBits (outputs G D) e.2).hits (bitsOf z').testBit := by
        have : middle G.length (bitsOf z') = h₁ := by rw [middle, even, Nat.mul_div_cancel_left _ (by decide)]
        exact this ▸ half
      have inside := Alike.halves_right (by rwa [len]) hz'' can' (by omega) (by omega)
      obtain ⟨x, hx, same⟩ := List.mem_map.1 inside
      obtain ⟨y', hy', hx⟩ := List.mem_flatMap.1 hx
      obtain ⟨e', he', rfl⟩ := List.mem_map.1 hx
      have here := Alike.member fits hy' he'
      rw [same, s', syndrome] at here
      obtain rfl := Alike.one_group fits hy hy' here.2.2.1
      exact ⟨e', he', by rw [same, l']; exact out⟩
    · have : middle G.length z = h₂ := by rw [middle, (S.second z hz').2.2, Nat.mul_div_cancel_left _ (by decide)]
      have half : h₂ ≤ (fromBits (outputs G D) e.2).hits z.testBit := this ▸ half
      omega
  have inside : Derives (same u (single (outputs G D))) D C words (fun r => r.errors ∈ t.numbers.map (fromBits (outputs G D)) ∧ B r) .le
      (t.total (· - 1) * (u ^ h₁ * (1 - u) ^ (G.length - h₁))) :=
    .upper (by simp) (fun _ => id) (.minus (Derives.in_table fits) one) (le_of_eq (by rw [← Alike.total_less fits, len]; push_cast; ring))
  have outside : Derives (same u (single (outputs G D))) D C words (fun r => r.errors.count = h₁ ∧ ¬ (¬ B r ∨ r.errors ∈ t.numbers.map (fromBits (outputs G D)))) .le 0 :=
    .sure (A := fun T => T.count = h₁) (B := fun r => ¬ B r ∨ r.errors ∈ t.numbers.map (fromBits (outputs G D))) fun T hT size => (answer T hT size).weaken fun c h =>
      (in_halves dets S halves less few hT size h).imp_left (same' T c)
  refine .upper (by simp) (fun r ⟨hb, size⟩ => ?_) (.union inside outside) (add_zero _).le
  by_cases m : r.errors ∈ t.numbers.map (fromBits (outputs G D))
  · exact .inl ⟨m, hb⟩
  · exact .inr ⟨size, fun h => h.elim (· hb) m⟩
end LogicalQ.Noise

namespace LogicalQ
open Noise Noise.BySyndrome
open DecoderProof (Graph)
variable {n : ℕ}

/-- **H-share for the first `k`**: from the lines of `StepsFewest.lean` to the theorem.  `ℙ[ E | |T| = k ]` is the same number for every decoder that takes a smallest set: `Σ (|F| − 1) / C(n, k)`. -/
theorem Experiment.holds_first (e : Experiment n) (f : Found) (S : Unseen) (g : Given) (checked : f.checked e = true) (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit))
    (sound : e.decoder.sound = true) (sized : e.decoder.sized = true) (named : ∀ V, (e.noise.values V).number f.parameter = V.number f.parameter)
    (simple : e.range = [[.num 0 0, .name f.parameter, .div (.num f.most.1 0) (.num f.most.2 0)]]) (most : (Nat.blt 0 f.most.1 && Nat.blt f.most.1 f.most.2) = true)
    (parameter : f.parameter ∈ e.numbers) (parts : f.parts = 1) (fitting : S.fits f = true)
    (kinds : e.noise.oneKind f.parameter (Placed.sites (Noise.placed e.resting (clean (unroll e.circuit)))) f.places.length = true)
    (small : (Nat.ble g.errors f.places.length && Nat.blt 0 g.sets) = true) (each : f.asked.each = true)
    (exactly : (Nat.beq g.errors S.half₁ && (Nat.beq g.low S.lost && (Nat.beq g.high S.lost && (Nat.beq (quotient S.graph.length S.half₁) g.sets &&
      (Nat.blt S.half₁ S.half₂ && Nat.ble S.half₁ S.most))))) = true)
    (least : ∀ V, e.InRange V → FewestFact.fewest.Holds e f S V)
    (answers : ∀ V, e.InRange V → FewestFact.answers.Holds e f S V)
    (unseen : ∀ V, e.InRange V → FewestFact.unseen.Holds e f S V)
    (alike : ∀ V, e.InRange V → FewestFact.alike.Holds e f S V)
    (right : e.Right := by exact Experiment.right_none rfl) (own : e.whose = .own := by rfl) (plain : f.shares = [] := by rfl) : e.HoldsGiven g := by
  simp only [Bool.and_eq_true, Nat.beq_eq, Nat.blt_eq, Nat.ble_eq] at exactly
  obtain ⟨hk, ha, hb, hm, less, few⟩ := exactly
  obtain ⟨-, perm, d1, d2⟩ := Unseen.fits_iff fitting
  let V₀ : Values := ⟨fun _ => f.most.1 / f.most.2, fun _ _ => 0, fun _ => ∅, fun _ _ => 0, fun _ => 0⟩
  have inside : e.InRange V₀ := (Experiment.inRange_iff simple V₀).2 ⟨by positivity, le_rfl⟩
  have least := least V₀ inside
  have answers := answers V₀ inside
  obtain ⟨sets, halves, table, low⟩ := alike V₀ inside
  have unseen : Small S.graph (2 * S.most) S.half₁ S.half₂ S.many₁ S.many₂ S.sets₁ S.sets₂ := unseen V₀ inside
  rw [sets] at unseen
  refine Experiment.holds_given_of e f S g checked fits sound sized named simple most parameter parts fitting kinds small (fun V _ T hT size => ?_)
    (fun V r0 r1 decoder is => ?_) right own plain
  · rw [Unseen.fits_sources fitting] at hT
    obtain ⟨x, -, rfl, -⟩ := hT.number
    have is : (fromBits (Noise.outputs S.graph f.bits) x).syndrome f.bits = S.graph.syndrome x.testBit := (number_flips d1 x).1
    have small : S.graph.syndrome x.testBit < 2 ^ f.bits := by rw [← is]; exact Nat.mod_lt _ (Nat.two_pow_pos _)
    refine Answer.smallest (K := S.most) (fewest_perm d2 d1 perm least) (answered_perm d2 d1 perm answers) small ?_ is
    rw [fromBits_count, manyBits_eq, Noise.outputs, List.length_map, ← count_size] at size
    omega
  have len : (Noise.outputs S.graph f.bits).length = S.graph.length := List.length_map _
  have fair : Fair (f.sources V) := by rw [Unseen.fits_sources fitting]; exact same_fair single_size r0.le (by push_cast; linarith)
  have answer : ∀ T, Possible (Noise.same (f.rate V) (single (Noise.outputs S.graph f.bits))) T → T.count = S.half₁ → Answer f.bits (told decoder) () T (Smallest S.graph (T.syndrome f.bits)) := fun T hT size => by
    obtain ⟨y, -, rfl, -⟩ := hT.number
    rw [fromBits_count, manyBits_eq, Noise.outputs, List.length_map, ← count_size] at size
    obtain ⟨o, a, b⟩ := is y (size.trans hk.symm)
    rw [← (number_flips d1 y).1] at a b
    exact Answer.of (told_computes decoder) a b
  have count : S.graph.length.choose S.half₁ = g.sets := (Nat.choose_eq_descFactorial_div_factorial _ _).trans hm
  refine ⟨f.rate V ^ S.half₁ * (1 - f.rate V) ^ (S.graph.length - S.half₁), ?_, ?_, ?_⟩
  · rw [Unseen.fits_sources fitting, prob_at single_size, single_length, len, hk, count, Nat.cast_one, one_mul, mul_assoc]
  · have rule := Derives.halves_least (C := told decoder) (words := ()) table r0.le r1.le (B := f.asked.run) fun T U hT hU ne c => Asked.each_other each (by
      show T.logical f.bits % _ ≠ U.logical f.bits % _
      rw [Nat.mod_eq_of_lt (hT.logical_lt low), Nat.mod_eq_of_lt (hU.logical_lt low)]
      exact ne) c
    rw [ha, hk]
    rw [← Unseen.fits_sources fitting] at rule
    exact rule.sound (told_computes decoder) fair
  · have rule := Derives.halves_most (words := ()) answer d1 unseen table halves less few r0.le r1.le (B := f.asked.run) fun T c h => Asked.each_same each h
    rw [hb, hk]
    rw [← Unseen.fits_sources fitting] at rule
    exact rule.sound (told_computes decoder) fair
end LogicalQ
