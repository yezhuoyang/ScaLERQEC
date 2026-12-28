import LerProof.Drawn
import DecoderProof.Lightest
import LerProof.LocalCircuit
/-!
# Limits from both sides, from draws of failures

`Drawn` has the law of a draw for any list of sets of marks.  Here the marks are the edges of the matching graph, and the
list is the one of a certificate.  Whether a pattern of faults is a failure is decided by the contract of the decoder, and
not by running one.  Let `y` be the edges that were flipped an odd number of times.

* `Graph.Sure`: every correction with minimal weight has the wrong observable.  Then all decoders within the contract fail.
* `Graph.Maybe`: some correction with minimal weight has the wrong observable.  Otherwise no decoder within the contract
  fails.

So the logical error rate of each decoder within the contract lies between the probabilities of these two events
(`noise_limits`).  Both are `U` times the probability that a draw is accepted and has the property, up to the direction of an
inequality (`draw_limits`).

The channels of the circuit are a definition here, `Circuit.channels`, since the numbers of accepted draws mean something
only if the law is known.  For a bound from above it was enough that there are some channels.  This needs one more check: no
two edges of the graph flip the same (`apartOk`).

The certificate also serves for the same circuit with weaker noise.  If no fault is more than `r` times as likely, the prices
may be `r` times as large.  And if every set has at least `t` marks, the sum of the products falls by the factor `r ^ t`.
-/
namespace LerProof
open DecoderProof

/-! ## What the law of the draws refers to -/

open DecoderProof.Graph in
/-- The edge that flips the same as the inverted results `m`: the same observables, and the same detectors among those that
the graph touches. -/
def _root_.DecoderProof.Graph.mark (G : Graph) (C : Circuit) (m : Nat → Bool) : Option Nat :=
  G.findIdx? fun g => g.dets == parities m C.detectors &&& G.touched && g.obs == parities m C.observables

/-- The noisy operations of a circuit, as channels.  Each fault has its probability and the edge that it flips if no other
fault occurs. -/
def Circuit.channels (C : Circuit) (G : Graph) : List Channel := Track.channels (G.mark C) C.ops

open DecoderProof.Graph in
/-- If the edges `y` are flipped, each correction that is lightest, up to the tolerance `κ`, has the wrong observables. -/
def _root_.DecoderProof.Graph.Sure (G : Graph) (κ : Nat) (y : Choice) : Prop :=
  ∀ x, G.Best (G.syndrome y) x κ → G.observables x ≠ G.observables y

open DecoderProof.Graph in
/-- If the edges `y` are flipped, some correction that is lightest, up to the tolerance `κ`, has the wrong observables. -/
def _root_.DecoderProof.Graph.Maybe (G : Graph) (κ : Nat) (y : Choice) : Prop :=
  ∃ x, G.Best (G.syndrome y) x κ ∧ G.observables x ≠ G.observables y

/-- A draw is accepted, and all decoders within the contract fail on the pattern. -/
def Drawn.Sure (G : Graph) (κ : Nat) : Option Tally → Prop := Accepted fun n => G.Sure κ n.odd

/-- A draw is accepted, and some decoder within the contract may fail on the pattern. -/
def Drawn.Maybe (G : Graph) (κ : Nat) : Option Tally → Prop := Accepted fun n => G.Maybe κ n.odd

namespace LocalTables

/-- The sets of edges that the search of the certificate finds.  The list may have a set several times. -/
noncomputable def sets (C : LocalTables) : List (List Nat) := C.rules.found C.net (C.net.m + 1) (.free C.net.near 0)

/-- One draw for the circuit `Ci`, with the sets of the certificate `C`, `r` times its prices, and the bound `U`. -/
noncomputable def draw (C : LocalTables) (G : Graph) (r U : Rat) (Ci : Circuit) : Chance (Option Drawn.Tally) :=
  Drawn.draw Ci.den (fun i => r * C.base.price i) U C.sets (Ci.channels G)

end LocalTables

/-! ## Different edges -/

/-- The two ends of an edge can be read off from the nodes below `n` that it touches and from the observable. -/
private theorem ends_of {n a b c d : Nat} {g : Nat → Bool} (ha : a ≤ n + 1) (hb : b ≤ n + 1) (ab : a ≠ b) (hc : c ≤ n + 1)
    (hd : d ≤ n + 1) (cd : c ≠ d) (same : ∀ x < n, ((a == x) ^^ (b == x)) = ((c == x) ^^ (d == x)))
    (obs : (((a == n + 1) ^^ (b == n + 1)) ^^ ((decide (a < n) && g a) ^^ (decide (b < n) && g b))) =
      (((c == n + 1) ^^ (d == n + 1)) ^^ ((decide (c < n) && g c) ^^ (decide (d < n) && g d)))) :
    (a = c ∧ b = d) ∨ (a = d ∧ b = c) := by
  have s₁ := same a; have s₂ := same b; have s₃ := same c; have s₄ := same d
  clear same
  have hs : ∀ x, x ≤ n + 1 → x < n ∨ x = n ∨ x = n + 1 := fun x _ => by omega
  rcases hs a ha with ha | rfl | rfl <;> rcases hs b hb with hb | rfl | rfl <;> rcases hs c hc with hc | rfl | rfl <;>
    rcases hs d hd with hd | rfl | rfl <;> grind

section
variable {G : Graph} {N : Net} {det : Nat → Nat} {gauge : Nat → Bool} (h : Names G N det gauge) (hN : N.Ok)
include h

/-- An edge flips the detectors of its ends. -/
private theorem dets_bit {i : Nat} (hi : i < G.length) {a : Nat} (ha : a < N.n) : G[i].dets.testBit (det a) = N.inc i a := by
  have (b : Nat) : (spot N det b).testBit (det a) = (b == a) := by
    rw [Bool.eq_iff_iff]
    by_cases hb : b < N.n
    · simpa [spot, hb, Nat.one_shiftLeft, Nat.testBit_two_pow] using ⟨h.inj b hb a ha, congrArg det⟩
    · simp [spot, hb]; omega
  rw [h.dets i hi, Nat.testBit_xor, this, this, Net.inc]

include hN

/-- Edges that flip the same have the same two ends. -/
private theorem same_ends {i j : Nat} (hi : i < G.length) (hj : j < G.length) (dets : G[i].dets = G[j].dets)
    (obs : G[i].obs = G[j].obs) : (N.u i = N.u j ∧ N.v i = N.v j) ∨ (N.u i = N.v j ∧ N.v i = N.u j) := by
  have same (a : Nat) (ha : a < N.n) : N.inc i a = N.inc j a := by rw [← dets_bit h hi ha, ← dets_bit h hj ha, dets]
  have hi' := h.count ▸ hi
  have hj' := h.count ▸ hj
  refine ends_of (g := gauge) (hN.u_le i hi') (hN.v_le i hi') (hN.loopless i hi') (hN.u_le j hj') (hN.v_le j hj')
    (hN.loopless j hj') same ?_
  rw [h.obs i hi, h.obs j hj] at obs
  have one {p q : Bool} (e : (if p then 1 else 0) = if q then 1 else 0) : p = q := by cases p <;> cases q <;> simp_all
  exact one obs

/-- Every edge flips something. -/
private theorem flips_something {i : Nat} (hi : i < G.length) : ¬ (G[i].dets = 0 ∧ G[i].obs = 0) := by
  rintro ⟨dets, obs⟩
  have none (a : Nat) (ha : a < N.n) : N.inc i a = false := by rw [← dets_bit h hi ha, dets, Nat.zero_testBit]
  have hi' := h.count ▸ hi
  have := hN.u_le i hi'; have := hN.v_le i hi'; have := hN.loopless i hi'
  have near : N.near = N.n + 1 := rfl
  have hu : ¬ N.u i < N.n := fun lt => by have := none _ lt; simp [Net.inc, Ne.symm (hN.loopless i hi')] at this
  have hv : ¬ N.v i < N.n := fun lt => by have := none _ lt; simp [Net.inc, hN.loopless i hi'] at this
  rw [h.obs i hi] at obs
  simp only [hu, hv, decide_false, Bool.false_and, Bool.xor_false, Net.inc] at obs
  have : N.u i = N.n ∧ N.v i = N.n + 1 ∨ N.u i = N.n + 1 ∧ N.v i = N.n := by omega
  rcases this with ⟨e₁, e₂⟩ | ⟨e₁, e₂⟩ <;> simp [e₁, e₂] at obs

end

namespace LocalTables
open Chance (number LowerLimit UpperLimit shots_proper)
variable {C : LocalTables} {near far : C.Ref}

/-- The arms lead to different nodes.  A node that has occurred has its bit in `seen`. -/
noncomputable def apartOk (arms : List C.Arm) : Nat → Bool :=
  List.rec (fun _ => true) (fun A _ ih seen => cond (Nat.beq (Nat.land (Nat.shiftRight seen A.to.a) 1) 0)
    (force (Nat.lor seen (Nat.shiftLeft 1 A.to.a)) ih) false) arms

/-- Node `b` has passed the checks, and its links lead to different nodes. -/
inductive Apart (C : LocalTables) (near far : C.Ref) : Nat → Prop
  | mk (b : C.Ref) (arms : List C.Arm) (inner rim : List C.Ref) (h : siteOk C near far b arms inner rim = true)
      (apart : apartOk arms 0 = true) : Apart C near far b.a

theorem apart_of {n : Nat} (hn : C.n + 2 = n) (all : All (C.Apart near far) 0 n) : ∀ b ≤ C.n + 1, C.Apart near far b :=
  fun b hb => all.get b (Nat.zero_le b) (by omega)

private theorem apart_nodup {arms : List C.Arm} {seen : Nat} (h : apartOk arms seen = true) :
    (∀ A ∈ arms, seen.testBit A.to.a = false) ∧ ∀ A ∈ arms, ∀ B ∈ arms, A.to.a = B.to.a → A = B := by
  induction arms generalizing seen with
  | nil => simp
  | cons A arms ih =>
    have h : cond (Nat.beq (Nat.land (Nat.shiftRight seen A.to.a) 1) 0)
      (force (Nat.lor seen (Nat.shiftLeft 1 A.to.a)) (apartOk arms)) false = true := h
    rw [force_eq, Backward.bit_eq] at h
    cases new : seen.testBit A.to.a
    · rw [new] at h
      obtain ⟨out, rest⟩ := ih h
      have out (B) (hB : B ∈ arms) : seen.testBit B.to.a = false ∧ A.to.a ≠ B.to.a := by
        have := out B hB
        rw [show Nat.lor seen (Nat.shiftLeft 1 A.to.a) = seen ||| 1 <<< A.to.a from rfl, Nat.testBit_or,
          Nat.one_shiftLeft, Nat.testBit_two_pow] at this
        simpa using this
      refine ⟨fun B hB => ?_, fun B hB B' hB' e => ?_⟩
      · rcases List.mem_cons.1 hB with rfl | hB
        · exact new
        · exact (out B hB).1
      · rcases List.mem_cons.1 hB with hB | hB <;> rcases List.mem_cons.1 hB' with hB' | hB'
        · rw [hB, hB']
        · exact absurd (hB ▸ e) (out B' hB').2
        · exact absurd (hB' ▸ e.symm) (out B hB).2
        · exact rest B hB B' hB' e
    · rw [new] at h; cases h

/-- All links at a node, and where they lead. -/
private theorem Apart.arms (h : C.Sites near far) {b : Nat} (apart : C.Apart near far b) : ∃ arms : List C.Arm,
    (∀ A ∈ arms, ((C.net.u A.i = b ∧ C.net.v A.i = A.to.a) ∨ (C.net.v A.i = b ∧ C.net.u A.i = A.to.a))) ∧
    (∀ i < C.net.m, C.net.u i = b ∨ C.net.v i = b → ∃ A ∈ arms, A.i = i) ∧
    ∀ A ∈ arms, ∀ B ∈ arms, A.to.a = B.to.a → A = B := by
  obtain ⟨r, arms, inner, rim, ok, apart⟩ := apart
  simp only [siteOk, Bool.and_eq_true] at ok
  have facts := arms_sound h ok.1.1.1
  exact ⟨arms, fun A hA => (facts.arm A hA).ends, facts.all, (apart_nodup apart).2⟩

/-- No two links have the same ends. -/
private theorem links_apart (h : C.Sites near far) (apart : ∀ b ≤ C.n + 1, C.Apart near far b) {i j : Nat} (hi : i < C.net.m)
    (hj : j < C.net.m) (same : (C.net.u i = C.net.u j ∧ C.net.v i = C.net.v j) ∨
      (C.net.u i = C.net.v j ∧ C.net.v i = C.net.u j)) : i = j := by
  have hN := net_ok h
  obtain ⟨arms, ends, all, one⟩ := (apart _ (hN.u_le i hi)).arms h
  obtain ⟨A, hA, rfl⟩ := all i hi (.inl rfl)
  obtain ⟨B, hB, rfl⟩ := all j hj (same.imp (·.1.symm) (·.1.symm))
  have := hN.loopless _ hi; have := hN.loopless _ hj
  have := ends A hA; have := ends B hB
  rw [one A hA B hB (by grind)]

/-! ## The marks of the faults -/

section
variable {P : Backward} {F : Tables.Frame} {G₁ G₂ : Graph} {Ci : Circuit}

theorem touched_inside {G : Graph} {S : Nat} (h : ∀ g ∈ G, g.dets &&& S = g.dets) : G.touched &&& S = G.touched := by
  induction G with
  | nil => exact Nat.zero_and _
  | cons g G ih =>
    show (g.dets ||| Graph.touched G) &&& S = g.dets ||| Graph.touched G
    rw [Nat.and_or_distrib_right, h g (by simp), ih fun g hg => h g (by simp [hg])]

/-- If the results show an edge, or nothing, then this is their mark. -/
theorem reads_mark (h : C.Sites near far) (apart : ∀ b ≤ C.n + 1, C.Apart near far b) (hC : P.Checked C.base F G₁ G₂ Ci)
    (m : Nat → Bool) (e : Option Nat) (does : Track.Does (G₁.map Backward.code) (Backward.view P Ci m) e) :
    G₁.mark Ci m = e := by
  have hs := Tables.sizes_sound h.base
  obtain ⟨names, inside⟩ := hC.names hs
  have hN := net_ok h
  have shown : Backward.view P Ci m = _root_.DecoderProof.pick (G₁.map Backward.code) (toggle quiet e) := by
    rw [does.flips, pick_quiet, Nat.zero_xor]
  obtain ⟨part, obs⟩ := hC.seen hs shown
  -- the detectors of the part and those that the edges touch show the same
  have part : parities m Ci.detectors &&& G₁.touched = G₁.syndrome (toggle quiet e) := by
    rw [← touched_inside inside, Nat.and_comm G₁.touched, ← Nat.and_assoc, part, syndrome_touched]
  unfold Graph.mark
  rw [part, obs]
  cases e with
  | none =>
    rw [List.findIdx?_eq_none_iff]
    intro g hg
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.1 hg
    have := flips_something names hN hi
    rw [toggle, Graph.syndrome_eq, Graph.observables_eq, pick_quiet, pick_quiet]
    simpa using this
  | some i =>
    have hi : i < G₁.length := by simpa using does.named i rfl
    have one {f : Edge → Nat} : _root_.DecoderProof.pick (G₁.map f) (toggle quiet (some i)) = f G₁[i] := by
      have := (Track.Does.edge (names := G₁.map f) (i := i) (E := f G₁[i]) (by simp [hi])).flips quiet
      rwa [pick_quiet, Nat.zero_xor] at this
    rw [Graph.syndrome_eq, Graph.observables_eq, one, one, List.findIdx?_eq_some_iff_getElem]
    refine ⟨hi, by simp, fun j hj => ?_⟩
    simp only [Bool.not_eq_true, Bool.and_eq_false_iff, beq_eq_false_iff_ne]
    by_cases dets : G₁[j].dets = G₁[i].dets
    · refine .inr fun obs => Nat.ne_of_lt hj ?_
      have hj : j < G₁.length := by omega
      exact links_apart h apart (names.count ▸ hj) (names.count ▸ hi) (same_ends names hN hj hi dets obs)
    · exact .inl dets

/-! ## The logical error rate lies between two probabilities -/

variable (h : C.Sites near far) (apart : ∀ b ≤ C.n + 1, C.Apart near far b) (hC : P.Checked C.base F G₁ G₂ Ci) {r : Rat}
  (h₀ : 0 ≤ r) (h₁ : r ≤ 1) {Ci' : Circuit} (below : Ci'.Below r Ci)
include h apart hC h₀ h₁ below

/-- The channels of the circuit act like its noise, and the prices cover them.  This also holds with weaker noise. -/
theorem coupled : Track.Coupled Ci' (Backward.Shown P G₁ Ci) (fun i => r * C.base.price i) (Ci'.channels G₁) := by
  have same : G₁.mark Ci' = G₁.mark Ci := by
    funext m; rw [Graph.mark, Graph.mark, below.detectors, below.observables]
  rw [Circuit.channels, same]
  exact hC.coupled (Tables.sizes_sound h.base) h₀ h₁ below (reads_mark h apart hC)

/-- **Limits from both sides.**  Whatever a decoder within the contract does, it fails when all lightest corrections are
wrong, and only when one of them is. -/
theorem noise_limits {D : Nat → Nat} {κ : Nat} (hD : MinWeight (G₁ ++ G₂) D κ) :
    (Drawn.noise Ci'.den (Ci'.channels G₁)).Pr (fun n => G₁.Sure κ n.odd) ≤ Ci'.ler D ∧
      Ci'.ler D ≤ (Drawn.noise Ci'.den (Ci'.channels G₁)).Pr fun n => G₁.Maybe κ n.odd := by
  have hs := Tables.sizes_sound h.base
  have c := coupled h apart hC h₀ h₁ below
  have proper := Drawn.noise_proper c.exclusive
  have law (A : Choice → Prop) : flipped Ci'.den (fun y => ind (A y)) (Ci'.channels G₁) quiet =
      (Drawn.noise Ci'.den (Ci'.channels G₁)).Pr fun n => A n.odd :=
    (Drawn.noise_odd Ci'.den (fun y => ind (A y)) (Ci'.channels G₁)).symm
  rw [Circuit.ler_expect]
  constructor
  · have right : Ci'.expect (fun s l => ind (¬ D s ≠ l)) ≤ flipped Ci'.den (fun y => ind (¬ G₁.Sure κ y)) _ quiet :=
      c.event_le fun s l y shown right sure => by
        obtain ⟨obs, x, best, answer⟩ := hC.answers hs hD shown
        exact right fun e => sure x best (by rw [answer, e, obs])
    have all := Ci'.expect_not fun s l => D s ≠ l
    rw [law, proper.pr_not] at right
    grind
  · rw [← law]
    refine c.event_le fun s l y shown wrong => ?_
    obtain ⟨obs, x, best, answer⟩ := hC.answers hs hD shown
    exact ⟨x, best, by rw [answer, ← obs]; exact wrong⟩

/-! ## The law of a draw for the circuit -/

omit h apart hC h₀ h₁ below in
/-- Each pattern on which a decoder within the contract may fail contains one of the sets of the certificate. -/
theorem sets_cover (h : C.Sites near far) (hC : P.Checked C.base F G₁ G₂ Ci) (n : Drawn.Tally)
    (maybe : G₁.Maybe C.base.shape.κ n.odd) : ∃ E ∈ C.sets, E.Nodup ∧ ∀ i ∈ E, 0 < n i := by
  have bad := ambiguous_bad (hC.names (Tables.sizes_sound h.base)).1 _ maybe
  obtain ⟨E, hE, nodup, all⟩ := Rules.cover (net_ok h) (rules_fit h) _ bad
  refine ⟨E, hE, nodup, fun i hi => ?_⟩
  have : n i % 2 = 1 := by simpa [Drawn.Tally.odd] using (all i hi).2
  omega

omit h apart hC h₀ h₁ below in
/-- Every set of a certificate has at least as many marks as the certificate has levels. -/
theorem sets_order {caps : Nat} {levels : List Level} (h : C.Counted near far caps levels) {t : Nat}
    (ht : levels.length = t) : ∀ E ∈ C.sets, t ≤ E.length :=
  fun _ hE => ht ▸ h.order hE

variable {U : Rat} {t : Nat} (order : ∀ E ∈ C.sets, t ≤ E.length) (pos : 0 < U) (hU : r ^ t * C.bound near ≤ U)
include order pos hU

omit pos in
/-- All numbers in the law of a draw for the circuit are probabilities. -/
theorem draw_proper : (C.draw G₁ r U Ci').Proper := by
  have c := coupled h apart hC h₀ h₁ below
  have start : C.rules.Visits C.net (.free C.net.near 0) := ⟨Nat.le_refl _, by omega, Int.natCast_nonneg _⟩
  have total : rsum C.sets (wgt C.base.price) ≤ C.bound near := bound_eq h ▸ (costs h).found_le (net_ok h) _ _ start
  exact Drawn.draw_proper c.exclusive c.priced (Rat.le_trans (rsum_scale order price_nonneg h₀ h₁)
    (Rat.le_trans (Rat.mul_le_mul_of_nonneg_left total (Rat.pow_nonneg h₀)) hU))

omit order hU in
/-- **Limits from the law of a draw.**  A decoder within the contract fails at least `U` times as often as a draw is accepted
on which all of them fail, and at most `U` times as often as a draw is accepted on which one of them may fail. -/
theorem draw_limits {D : Nat → Nat} (hD : MinWeight (G₁ ++ G₂) D C.base.shape.κ) :
    U * (C.draw G₁ r U Ci').Pr (Drawn.Sure G₁ C.base.shape.κ) ≤ Ci'.ler D ∧
      Ci'.ler D ≤ U * (C.draw G₁ r U Ci').Pr (Drawn.Maybe G₁ C.base.shape.κ) := by
  have c := coupled h apart hC h₀ h₁ below
  have cancel (a : Rat) : U * (a / U) = a := by rw [Rat.mul_comm]; exact Rat.div_mul_cancel (Rat.ne_of_gt pos)
  obtain ⟨low, high⟩ := noise_limits h apart hC h₀ h₁ below hD
  constructor
  · have := Rat.mul_le_mul_of_nonneg_left (Drawn.draw_le (𝓕 := C.sets) c.exclusive c.priced (Rat.le_of_lt pos)
      fun n => G₁.Sure C.base.shape.κ n.odd) (Rat.le_of_lt pos)
    rw [cancel] at this
    exact Rat.le_trans this low
  · rw [draw, Drawn.Maybe, Drawn.draw_law c.priced (sets_cover h hC), cancel]
    exact high

/-! ## Many draws -/

/-- **What the numbers of accepted draws prove.**  Let `lo` and `hi` be limits for `a` accepted draws on which all decoders
within the contract fail, and `b` on which one of them may fail.  Then the logical error rate of each of these decoders lies
between the limits, or the numbers `a` and `b` are unlikely. -/
theorem drawn {n a b : Nat} {δ lo hi : Rat} (h₂ : LowerLimit U n a δ lo) (h₃ : UpperLimit U n b δ hi) {D : Nat → Nat}
    (hD : MinWeight (G₁ ++ G₂) D C.base.shape.κ) : (lo ≤ Ci'.ler D ∧ Ci'.ler D ≤ hi) ∨
      (C.draw G₁ r U Ci').Unlikely n a b (Drawn.Sure G₁ C.base.shape.κ) (Drawn.Maybe G₁ C.base.shape.κ) δ :=
  have ⟨low, high⟩ := draw_limits h apart hC h₀ h₁ below pos hD
  (draw_proper h apart hC h₀ h₁ below order hU).limits low high h₂ h₃

/-- **What the procedure is worth.**  A rule tells the limits for all possible numbers of accepted draws.  Then `n` draws
lead to limits that are wrong for some decoder within the contract with a probability of at most `2 δ`. -/
theorem drawn_confidence {n : Nat} {δ : Rat} (hδ : 0 ≤ δ) {lower upper : Nat → Rat}
    (h₂ : ∀ a ≤ n, LowerLimit U n a δ (lower a)) (h₃ : ∀ b ≤ n, UpperLimit U n b δ (upper b)) :
    Chance.Pr (shots (C.draw G₁ r U Ci') n) (fun l => ∃ D, MinWeight (G₁ ++ G₂) D C.base.shape.κ ∧
      ¬ (lower (number (Drawn.Sure G₁ C.base.shape.κ) l) ≤ Ci'.ler D ∧
        Ci'.ler D ≤ upper (number (Drawn.Maybe G₁ C.base.shape.κ) l))) ≤ δ + δ := by
  have proper := draw_proper h apart hC h₀ h₁ below order hU
  refine Rat.le_trans ((shots_proper proper n).pr_mono fun l => ?_)
    (proper.confidence (Drawn.Sure G₁ C.base.shape.κ) (Drawn.Maybe G₁ C.base.shape.κ) hδ h₂ h₃)
  rintro ⟨D, hD, wrong⟩ ⟨low, high⟩
  have limits := draw_limits h apart hC h₀ h₁ below pos hD
  exact wrong ⟨Rat.le_trans low limits.1, Rat.le_trans limits.2 high⟩

end

end LocalTables

end LerProof
