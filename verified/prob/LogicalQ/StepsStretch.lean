import LogicalQ.StepsFast
import LogicalQ.StepsRounds
import LogicalQ.BackwardsFast
/-!
# The table of errors, one stretch of the circuit after the other

`Found.table` goes back through the whole circuit in one computation, and the kernel keeps its numbers until the end.  Here the circuit is cut into stretches, for example the
rounds of a loop.  For each of them the kernel is told what an error after it flips, computes what an error before it flips, and compares the errors in it with the places
of the certificate.  `Stretch.join` puts two stretches together, and `Stretch.table` is the table of the whole circuit.

`Found.Right` is what the rules need to know about a circuit: it is the one of the assertion, its errors have these places, and without errors nothing is flipped.
-/
set_option linter.dupNamespace false
namespace LogicalQ

namespace Noise
open ScalerCore ScalerCore.Clifford

/-! ## Lists that are put together -/

theorem weights_append {names : Terms} {L m α β : ℕ} : ∀ {S T : List Fault} {A B : List (ℕ × List (ℕ × ℕ))},
    weights names L m α β S = some A → weights names L m α β T = some B → weights names L m α β (S ++ T) = some (A ++ B) := by
  intro S
  induction S with
  | nil => intro T A B h h'; simp only [weights, Option.some.injEq] at h; subst h; exact h'
  | cons r S ih =>
    intro T A B h h'
    simp only [weights, Option.bind_eq_some_iff] at h
    obtain ⟨l, h1, W, h2, h3⟩ := h
    split_ifs at h3 with ok
    obtain rfl := Option.some.inj h3
    simp only [List.cons_append, weights, h1, ih h2 h', Option.bind_some, if_pos ok]

theorem gathered_append {A B : List (ℕ × List (ℕ × ℕ))} {U V : List (List ℕ)} {k l : List ℕ} (size : U.length = k.length) (h : gathered A U k = true)
    (h' : gathered B V l = true) : gathered (A ++ B) (U ++ V) (k ++ l) = true := by
  have h := of_decide_eq_true h
  have h' := of_decide_eq_true h'
  refine decide_eq_true ?_
  rw [List.map_append, List.filter_append, h, h', List.zipWith_append size]

theorem sharedOf_append {S T : List Fault} {N : ℕ} {names : Terms} {L α β : ℕ} {U V : List (List ℕ)} {k l : List ℕ} (size : U.length = k.length)
    (h : sharedOf S N names L α β U k = true) (h' : sharedOf T N names L α β V l = true) : sharedOf (S ++ T) N names L α β (U ++ V) (k ++ l) = true := by
  unfold sharedOf at h h' ⊢
  split at h <;> [rename_i A hA; simp at h]
  split at h' <;> [rename_i B hB; simp at h']
  rw [weights_append hA hB]
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h h' ⊢
  obtain ⟨⟨⟨⟨a1, a2⟩, a3⟩, a4⟩, a5⟩ := h
  obtain ⟨⟨⟨⟨b1, -⟩, b3⟩, b4⟩, b5⟩ := h'
  exact ⟨⟨⟨⟨by rw [List.all_append, a1, b1]; rfl, a2⟩, gathered_append size a3 b3⟩, by rw [List.all_append, a4, b4]; rfl⟩,
    by rw [List.zip_append size, List.all_append, a5, b5]; rfl⟩

theorem Source.among_mono {m n : ℕ} (h : m ≤ n) {s : Source} (hs : s.among m = true) : s.among n = true := by
  cases s with
  | fault gap =>
    simp only [Source.among] at hs ⊢
    split_ifs at hs ⊢ <;> simp only [decide_eq_true_eq] at hs ⊢ <;> omega
  | wrong => simp only [Source.among, decide_eq_true_eq] at hs ⊢; omega
  | pair => simp only [Source.among, decide_eq_true_eq] at hs ⊢; exact ⟨hs.1, by omega, by omega⟩
  | erased => simp [Source.among] at hs
theorem Source.among_later {n : ℕ} (k : ℕ) {s : Source} (hs : s.among n = true) : (s.later k).among (k + n) = true := by
  cases s with
  | fault gap =>
    simp only [Source.among, Source.later, Gap.later] at hs ⊢
    split_ifs at hs ⊢ <;> simp only [decide_eq_true_eq] at hs ⊢ <;> omega
  | wrong => simp only [Source.among, Source.later, decide_eq_true_eq] at hs ⊢; omega
  | pair => simp only [Source.among, Source.later, Gap.later, decide_eq_true_eq] at hs ⊢; exact ⟨hs.1, by omega, by omega⟩
  | erased => simp [Source.among] at hs

/-- The rows of some lines depend only on what comes directly after them. -/
theorem rowsOf_after {one l l' : List Seen} {x y : Seen} (e : x.before = y.before) {S : List Source} (hS : S.all (·.among one.length) = true) (r : ℕ) :
    rowsOf (one ++ x :: l) 0 S r = rowsOf (one ++ y :: l') 0 S r := by
  have same : List.Forall₂ (Seen.Moved id) one one := List.forall₂_same.2 fun _ _ => ⟨⟨fun _ => rfl, fun _ => rfl⟩, ⟨fun _ => rfl, fun _ => rfl⟩, (List.map_id _).symm⟩
  have := rowsOf_moved (φ := id) (fun _ _ => rfl) same (last := y) (last' := x) (l := l') (l' := l) (by rw [e]; exact ⟨fun _ => rfl, fun _ => rfl⟩) hS r r
  rw [this, show (Fault.moved id) = id by funext f; simp [Fault.moved], List.map_id]

/-! ## Stretches -/

/-- How the places of a certificate are read: `D` bits for the decoder and `w` in all, `n` qubits, and the rates as in `sharedOf`. -/
structure Reading where
  w : ℕ
  D : ℕ
  n : ℕ
  names : Terms
  L : ℕ
  α : ℕ
  β : ℕ

/-- **A stretch of a circuit**: the lines `lines` go from the position `p` to `q`.  If an error after them flips what `b` says, then an error before them flips what `a` says,
and the errors in them have the places `U` with the shares `k`. -/
def Stretch (R : Reading) (given : List (List Op)) (lines : List Noisy) (p q : Pos) (a b : Flat) (U : List (List ℕ)) (k : List ℕ) : Prop :=
  U.length = k.length ∧ ∃ c, steps given (clean lines) = some c ∧ after (allOps c) p = q ∧
    (∀ op ∈ allOps c, plain op = true ∧ op.isFault = false ∧ op.physical R.n) ∧ (∀ s ∈ sources lines, s.among c.length = true ∧ s.below R.n = true) ∧
    ∀ s : Sens, b.Shows R.w s → a.Shows R.w (goBack R.D (allOps c) p s).2 ∧ ∃ T, sharedOf T R.w R.names R.L R.α R.β U k = true ∧
      ∀ x l, x.before = s → rowsOf (seen R.D c p s ++ x :: l) 0 (sources lines) 0 = T

/-- What the kernel checks for one stretch. -/
def stretch (R : Reading) (given : List (List Op)) (lines : List Noisy) (p q : Pos) (a b : Flat) (U : List (List ℕ)) (k : List ℕ) : Bool :=
  match steps given (clean lines) with
  | none => false
  | some c => Nat.beq U.length k.length && (decide (after (allOps c) p = q) && ((allOps c).all (fun op => plain op && decide (op.isFault = false ∧ op.physical R.n)) &&
      ((sources lines).all (fun s => s.among c.length && s.below R.n) &&
      match walk R.w R.D (places c p []).1 [⟨b, {}, []⟩] with
      | none => false
      | some l => Nat.beq (l.headD {}).before.x a.x && (Nat.beq (l.headD {}).before.z a.z && (Nat.beq (l.headD {}).before.recs a.recs &&
          sharedOf (rowsFound R.w l 0 (sources lines) 0) R.w R.names R.L R.α R.β U k)))))

theorem Stretch.of {R : Reading} {given : List (List Op)} {lines : List Noisy} {p q : Pos} {a b : Flat} {U : List (List ℕ)} {k : List ℕ}
    (h : stretch R given lines p q a b U k = true) : Stretch R given lines p q a b U k := by
  unfold stretch at h
  split at h <;> [cases h; rename_i c hc]
  simp only [Bool.and_eq_true, Nat.beq_eq, decide_eq_true_eq, List.all_eq_true] at h
  obtain ⟨size, stop, ops, src, h⟩ := h
  refine ⟨size, c, hc, stop, ops, src, fun s hs => ?_⟩
  split at h <;> [cases h; rename_i l hl]
  simp only [Bool.and_eq_true, Nat.beq_eq] at h
  obtain ⟨hx, hz, hr, places⟩ := h
  obtain ⟨m, hm, e⟩ := Turn.walk_seen (e := ⟨b, {}, []⟩) (s := s) ⟨hs, .empty, rfl⟩ hl
  obtain rfl : m = l := Option.some.inj e
  have head := head_shows hm
  rw [seen_head _ _ _ ⟨s, {}, []⟩] at head
  rw [rowsFound_eq hm] at places
  refine ⟨⟨hx ▸ head.x, hz ▸ head.z, hr ▸ head.recs⟩, _, places, fun x l' e => ?_⟩
  exact rowsOf_after e (by rw [seen_length]; exact List.all_eq_true.2 fun s hs => (src s hs).1) 0

/-- **One stretch after the other** -/
theorem Stretch.join {R : Reading} {given given' : List (List Op)} {lines lines' : List Noisy} {p q r : Pos} {a b c : Flat} {U V : List (List ℕ)} {k l : List ℕ}
    (h : Stretch R given lines p q a b U k) (h' : Stretch R given' lines' q r b c V l) :
    Stretch R (given ++ given') (lines ++ lines') p r a c (U ++ V) (k ++ l) := by
  obtain ⟨size, A, hA, rfl, ops, src, flips⟩ := h
  obtain ⟨size', B, hB, rfl, ops', src', flips'⟩ := h'
  have len : (clean lines).length = A.length := (steps_length hA).symm
  have src_eq : sources (lines ++ lines') = sources lines ++ (sources lines').map (·.later A.length) := by
    rw [sources_append, ← sources_later, len]
  refine ⟨by rw [List.length_append, List.length_append, size, size'], A ++ B, by rw [clean_append]; exact steps_append hA hB, by rw [allOps_append, after_append],
    fun op hop => ?_, fun s hs => ?_, fun s hs => ?_⟩
  · rw [allOps_append] at hop; exact (List.mem_append.1 hop).elim (ops op) (ops' op)
  · rw [src_eq, List.mem_append] at hs
    rw [List.length_append]
    rcases hs with hs | hs
    · exact ⟨Source.among_mono (by omega) (src s hs).1, (src s hs).2⟩
    · obtain ⟨t, ht, rfl⟩ := List.mem_map.1 hs
      exact ⟨Source.among_later _ (src' t ht).1, Source.later_below (src' t ht).2⟩
  · obtain ⟨b1, T', places', rows'⟩ := flips' s hs
    obtain ⟨a1, T, places, rows⟩ := flips _ b1
    refine ⟨by rw [allOps_append, goBack_append]; exact a1, T ++ T', sharedOf_append size places places', fun x t e => ?_⟩
    rw [seen_append, List.append_assoc, src_eq, rowsOf_append _ _ (List.all_eq_true.2 fun s hs => (src s hs).1)]
    obtain ⟨y, t', e'⟩ : ∃ y t', seen R.D B (after (allOps A) p) s ++ x :: t = y :: t' := List.exists_cons_of_ne_nil (by simp)
    have head := seen_head R.D B (after (allOps A) p) x t
    rw [e, e'] at head
    congr 1
    · rw [e']; exact rows y t' head
    · have := rowsOf_later (seen R.D A p (goBack R.D (allOps B) (after (allOps A) p) s).2) (seen R.D B (after (allOps A) p) s ++ x :: t) 0 (sources lines') 0
      rw [seen_length] at this
      rw [this]; exact rows' x t e

/-- **The rounds of a loop, and what comes after it.**  Before round `t` the position is `at_ t`, and errors flip what `state t` says.  Each round has `m` places. -/
theorem Stretch.rounds {R : Reading} {once behind : List (List Op)} {round last : List Noisy} {at_ : ℕ → Pos} {state : ℕ → Flat} {m : ℕ} {U : List (List ℕ)} {k : List ℕ}
    {q : Pos} {b : Flat} (N : ℕ) (each : ∀ t < N, Stretch R once round (at_ t) (at_ (t + 1)) (state t) (state (t + 1)) ((U.drop (m * t)).take m) ((k.drop (m * t)).take m))
    (after : Stretch R behind last (at_ N) q (state N) b (U.drop (m * N)) (k.drop (m * N))) :
    Stretch R ((List.replicate N once).flatten ++ behind) ((List.replicate N round).flatten ++ last) (at_ 0) q (state 0) b U k := by
  have go : ∀ j ≤ N, Stretch R ((List.replicate j once).flatten ++ behind) ((List.replicate j round).flatten ++ last) (at_ (N - j)) q (state (N - j)) b
      (U.drop (m * (N - j))) (k.drop (m * (N - j))) := by
    intro j
    induction j with
    | zero => intro _; exact after
    | succ j ih =>
      intro hj
      have h := each (N - (j + 1)) (by omega)
      have h' := ih (by omega)
      rw [show N - (j + 1) + 1 = N - j by omega] at h
      have next : m * (N - j) = m * (N - (j + 1)) + m := by rw [show N - j = N - (j + 1) + 1 by omega]; ring
      rw [next, ← List.drop_drop, ← List.drop_drop] at h'
      have := h.join h'
      rw [List.take_append_drop, List.take_append_drop] at this
      simpa only [List.replicate_succ, List.flatten_cons, List.append_assoc] using this
  simpa using go N le_rfl

/-- What the kernel checks at the end of the circuit: an error there flips what `b` says, and the bits and the operators are ones of this circuit. -/
def Asked.last (A : Asked) (n : ℕ) (start : Start) (q : Pos) (Ps : List Product) (b : Flat) : Bool :=
  let e := goFlat (A.bits.length + A.parts.length) A.bits.length (A.tail Ps q.recs) q {}
  e.1 && (Nat.beq e.2.2.x b.x && (Nat.beq e.2.2.z b.z && (Nat.beq e.2.2.recs b.recs && ((A.tail Ps q.recs).all (fun op => decide (op.isFault = false ∧ op.physical n)) &&
    (decide (0 < start.length) && (A.fits q.recs Ps.length && together Ps))))))

/-- **The table of the whole circuit** -/
theorem Stretch.table {A : Asked} {R : Reading} {start : Start} {given : List (List Op)} {lines : List Noisy} {q : Pos} {Ps : List Product} {a b : Flat} {U : List (List ℕ)} {k : List ℕ}
    (h : Stretch R given lines (after (start.map fun x => (.pad x.2 : Op))) q a b U k) (last : A.last R.n start q Ps b = true)
    (width : R.w = A.bits.length + A.parts.length := by rfl) (bits : R.D = A.bits.length := by rfl) :
    ∃ T, A.table R.n start given lines Ps = some T ∧ sharedOf T (A.bits.length + A.parts.length) R.names R.L R.α R.β U k = true := by
  obtain ⟨size, c, hc, rfl, ops, src, flips⟩ := h
  rw [bits] at flips
  simp only [Asked.last, Bool.and_eq_true, Nat.beq_eq, List.all_eq_true, decide_eq_true_eq] at last
  obtain ⟨h1, x, z, recs, h2, h3, h4, h5⟩ := last
  obtain ⟨-, shows, -⟩ := goFlat_right (w := A.bits.length + A.parts.length) .empty h1
  obtain ⟨-, T, places, rows⟩ := flips _ (by rw [width]; exact ⟨x ▸ shows.x, z ▸ shows.z, recs ▸ shows.recs⟩)
  refine ⟨T, ?_, width ▸ places⟩
  have base : (after ((start.map fun x => (.pad x.2 : Op)) ++ allOps c)).recs = (after (allOps c) (after (start.map fun x => (.pad x.2 : Op)))).recs := by rw [after_append]
  rw [Asked.table, hc, Option.bind_some]
  simp only [base]
  rw [if_pos ⟨fun op hop => (List.mem_append.1 hop).elim (fun hop => (ops op hop).2) (h2 op), fun op hop => (ops op hop).1, h3, h4, h5,
    reports_none fun s hs => Source.among_report (src s hs).1, List.all_eq_true.2 fun s hs => (src s hs).2⟩, lookTo_seen]
  exact congrArg some (rows ⟨_, {}, []⟩ [] rfl)

/-- **By Born's rule**, for places with their own probabilities, if without errors nothing is flipped. -/
theorem Derives.ends_quiet {M : Model} {data : Data} {resting : List ℕ} {n : ℕ} {start : Start} {given : List (List Op)} {circuit : List Noisy}
    {Ps : List Product} {A : Asked} {T : List Fault} {X : Type} {C : DecoderProof.IR.Decoder X} {words : X} {decoder : ℕ → Option ℕ}
    {names : Terms} {L α β : ℕ} {U : List (List ℕ)} {k : List ℕ} {t : ℝ} {s : Sign} {q : ℝ}
    (derived : Derives (shared (t / L) U k) A.bits.length C words A.run s q) (computes : Computes C words decoder)
    (hM : M.IsNoiseOf data resting circuit) (table : A.table n start given circuit Ps = some T)
    (quiet : ∀ c, steps given (clean circuit) = some c → A.Quiet n start c Ps)
    (is : sharedOf T (A.bits.length + A.parts.length) names L α β U k = true) {V : Values} (hV : data.Fits V)
    (hn : names.Right (M.values V) t) (h0 : 0 ≤ t) (h1 : t ≤ α / β) : M.Ends resting n start given circuit V Ps (A.holds decoder) s q := by
  classical
  unfold sharedOf at is
  split at is <;> [rename_i W i5; simp at is]
  simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at is
  obtain ⟨⟨⟨⟨i3, hL, hβ, i4⟩, together⟩, low⟩, few⟩ := is
  obtain ⟨fine, rows⟩ := weights_right hn hL hβ i4 h0 h1 i5
  obtain ⟨hu, hq⟩ := alike_pos hL hβ i4 h0 h1
  refine Model.ends_sum hM table quiet i3 decoder hV fine ?_
  have := derived.sound computes (shared_fair few hu hq)
  rw [risk_sum] at this
  exact (congrArg (s.Holds · q) (prob_shared rows together low (A.of decoder))).mp this
end Noise
open Noise ScalerCore.Clifford

/-! ## The rules for such a circuit -/
section
variable {n : ℕ} {e : Experiment n} {f : Found} {V : Values}

/-- **What the rules need to know about the circuit**: it is the one of the assertion, its errors have the places of `f`, and without errors nothing is flipped. -/
def Found.Right (f : Found) (e : Experiment n) : Prop :=
  e.same f.given = true ∧ e.asked = some (f.asked, f.operators) ∧ f.shares ≠ [] ∧ ∀ x : List Bool, x.length = e.bits.length → ∃ start c T, e.start x = some start ∧
    steps f.given (clean (unroll e.circuit)) = some c ∧ f.asked.Quiet (n + e.apart.length) start c f.operators ∧
    f.asked.table (n + e.apart.length) start f.given (unroll e.circuit) f.operators = some T ∧
    sharedOf T (f.asked.bits.length + f.asked.parts.length) [(f.parameter, 1, 1, 1)] f.parts f.most.1 f.most.2 f.places f.shares = true

/-- How the certificate of `f` is read. -/
def Found.reading (f : Found) (n : ℕ) : Reading := ⟨f.asked.bits.length + f.asked.parts.length, f.asked.bits.length, n, [(f.parameter, 1, 1, 1)], f.parts, f.most.1, f.most.2⟩

/-- The table can be computed for one `x`, and the values without errors for all `x` at the same time. -/
theorem Found.Right.of {s : Start} {q : Pos} {a b : Flat} (same : f.same e = true) (known : f.known e = true) (own : f.shares ≠ []) (start : e.start [] = some s)
    (all : Stretch (f.reading (n + e.apart.length)) f.given (unroll e.circuit) (after (s.map fun x => (.pad x.2 : Op))) q a b f.places f.shares)
    (last : f.asked.last (n + e.apart.length) s q f.operators b = true) : f.Right e := by
  simp only [Found.same, Bool.and_eq_true, decide_eq_true_eq] at same
  obtain ⟨T, table, places⟩ := all.table last
  refine ⟨same.1, same.2, own, fun x hx => ?_⟩
  unfold Found.known at known
  split at known <;> [rename_i signs c h1 h2; cases known]
  rw [e.start_signs, h1, Option.map_some, Option.some.injEq] at start
  subst start
  have table : f.asked.table (n + e.apart.length) (signs.at e.bits.length x) f.given (unroll e.circuit) f.operators = some T :=
    (Asked.table_signs _ _ _ _ x [] _ _ _).trans table
  refine ⟨signs.at e.bits.length x, c, T, by rw [e.start_signs, h1, Option.map_some], h2, ?_, table, places⟩
  rcases Bool.or_eq_true_iff.1 known with h | h
  · exact Asked.quiet (Asked.settledAll_right h _ _) _
  · exact Asked.known_right table h2 h

/-- **H-flow**: the program and the noise.  Each error flips the results and the operators that do not commute with it. -/
theorem Found.Right.flow (h : f.Right e) : Fact.flow.Holds e f V := fun x hx => by
  obtain ⟨start, c, T, h1, h2, h3, h4, -⟩ := h.2.2.2 x hx
  exact ⟨start, c, h1, h2, fun φ decoder ψ E hψ => Asked.flipped (A := { f.asked with event := φ }) (T := T) h4 h2 h3 decoder hψ E⟩

/-- **Outcomes with the same effect** are one error: the law of the flipped bits is that of the noise of the circuit. -/
theorem Found.Right.merged (h : f.Right e) (named : (e.noise.values V).number f.parameter = V.number f.parameter) (h0 : 0 ≤ V.number f.parameter)
    (h1 : V.number f.parameter ≤ f.most.1 / f.most.2) {s : Start} {T : List Fault} (hs : e.start [] = some s)
    (hT : f.asked.table (n + e.apart.length) s f.given (unroll e.circuit) f.operators = some T) (event : ℕ → Bool) :
    ℙ (f.sources V) (fun S => event S.flips = true) =
      ∑ v ∈ Finset.range (2 ^ (f.asked.bits.length + f.asked.parts.length)), if event v then weight (T.map (Fault.row (e.noise.values V))) v else 0 := by
  obtain ⟨start, c, T', h2, -, -, h4, h5⟩ := h.2.2.2 _ (List.length_replicate (n := e.bits.length) (a := false))
  rw [e.start_zeros, hs] at h2
  obtain rfl := Option.some.inj h2
  obtain rfl := Option.some.inj (h4.symm.trans hT)
  rw [Found.sources_shared h.2.2.1]
  exact prob_sharedOf h5 (by simp [Terms.Right, named]) h0 h1 event

/-- **From the last lines to the assertion, for every decoder.**  Each line is a bound for all programs and all their inputs.  Each function from the bits of the decoder to an answer or
`⊥` is what one of these programs answers (`every_function`), so the bound is one for each function. -/
theorem Found.Right.every (h : f.Right e) (whose : e.whose = .every) (least : ∀ b ∈ e.ends, b.1 = .ge) (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit))
    (named : ∀ V, (e.noise.values V).number f.parameter = V.number f.parameter)
    (range : ∀ V, e.InRange V → 0 ≤ V.number f.parameter ∧ V.number f.parameter ≤ f.most.1 / f.most.2)
    (lines : ∀ V, e.InRange V → ∀ b ∈ e.ends, (Fact.bound true b.1 b.2).Holds e f V) (right : e.Right := by exact Experiment.right_none rfl) : e.Holds := by
  refine ⟨right, f.given, f.asked, f.operators, h.1, h.2.1, fun V fits_V inside x hx => ?_⟩
  obtain ⟨start, c, T, h1, h2, h3, h4, h5⟩ := h.2.2.2 x hx
  refine ⟨start, h1, ?_⟩
  simp only [whose]
  refine ⟨least, fun decoder b hb => ?_⟩
  obtain ⟨C, computes⟩ := every_function decoder
  have derived := lines V inside b hb C ()
  rw [Found.sources_shared h.2.2.1] at derived
  exact Derives.ends_quiet derived computes fits h4 (fun c' hc' => by obtain rfl := Option.some.inj (h2.symm.trans hc'); exact h3) h5 fits_V (by simp [Terms.Right, named]) (range V inside).1
    (range V inside).2
end
end LogicalQ
