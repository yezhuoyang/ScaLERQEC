import LogicalQ.ProgramCurve
import LerProof.EveryPieces
/-!
# The bridge from programs to the theorems about circuits

LerProof has theorems about circuits: `Derives … (C.withNoise …) … .le q`.  This page says when they are about a program with noise in LogicalQ.

`asOps` reads the lines of the program, with their noise, as the operations of such a circuit.  No loop has to be written out for this: `asOps_append` cuts a circuit into
its parts, and `n` may be a variable.  `Below.all` goes back through the operations and lists what every error flips.  Then

* `Below.expect`: a circuit of LerProof has the law of this list;
* `asOps_shares`: the table of the program (`Asked.table`) has the same list as its shares;
* `Asked.bridge`: so every event about the bits of the decoder and the answer has the probability in the program that it has in the circuit, for every value of `p`, which is a
  real number and stays a name.

The operations may be H, S, CX, CZ, resets and measurements in the bases X and Z, and measurements of X·X and Z·Z.  The noise can be any channel of Pauli operators and flipped results.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerCore.Clifford
open Finset (range)
open Curves (rate)
open LerProof (PauliFrame outcome oneOf parities)
open LerProof.Track (bitsBefore phasesBefore combine Views Tracks)

/-! ## What the errors in a circuit of LerProof flip -/

/-- What one more X flips and what one more Z flips, for each qubit at a point of a circuit, and the errors behind this point: what they flip, each with its share. -/
structure Below where
  x : ℕ → ℕ := fun _ => 0
  z : ℕ → ℕ := fun _ => 0
  rows : Shares := []

/-- One operation back.  `R i` is what the result `i` flips. -/
def Below.before (R : ℕ → ℕ) (op : LerProof.Op) (t : Below) : Below := ⟨bitsBefore t.x t.z R op, phasesBefore t.x t.z op, match op with
  | .noise l => (l.map fun a => (LerProof.Track.effect t.x t.z R a, a.p)) :: t.rows
  | _ => t.rows⟩
/-- All operations back. -/
def Below.all (R : ℕ → ℕ) (ops : List LerProof.Op) (t : Below) : Below := ops.foldr (Below.before R) t

theorem Below.all_append (R : ℕ → ℕ) (a b : List LerProof.Op) (t : Below) : Below.all R (a ++ b) t = Below.all R a (Below.all R b t) := List.foldr_append

theorem rate_mean (r : List (ℕ × ℕ)) (u c : ℝ) (F : ℕ → ℝ) : (1 - rate r * u) * c + (r.map fun x => x.2 * u * F x.1).sum = c + (r.map fun x => x.2 * u * (F x.1 - c)).sum := by
  induction r with
  | nil => simp [rate]
  | cons x r ih =>
    have e : (rate (x :: r) : ℝ) = x.2 + rate r := by simp [rate]
    simp only [List.map_cons, List.sum_cons, e]
    linarith

theorem rsum_cast {α : Type} (l : List α) (F : α → ℚ) : ((LerProof.rsum l F : ℚ) : ℝ) = (l.map fun a => (F a : ℝ)).sum := by
  induction l with
  | nil => rw [LerProof.rsum_nil]; simp
  | cons a l ih => rw [LerProof.rsum_cons, Rat.cast_add, ih, List.map_cons, List.sum_cons]

/-- **The law of a circuit is the law of this list.** -/
theorem Below.law {view : (ℕ → Bool) → ℕ} {R : ℕ → ℕ} (views : Views R view) (den : ℕ) (g : ℕ → ℚ) (ops : List LerProof.Op) :
    Tracks (fun s => view (LerProof.Sweep.finish ops s).m) (Below.all R ops {}).x (Below.all R ops {}).z R ∧
    ∀ s, ((outcome den (fun s => g (view s.m)) ops s : ℚ) : ℝ) = (Below.all R ops {}).rows.mean (1 / den) (fun v => (g v : ℝ)) (view (LerProof.Sweep.finish ops s).m) := by
  induction ops with
  | nil => exact ⟨⟨fun _ _ => (Nat.xor_zero _).symm, fun _ _ => (Nat.xor_zero _).symm, fun s => views s.m⟩, fun s => rfl⟩
  | cons op ops ih =>
    obtain ⟨tracks, law⟩ := ih
    refine ⟨tracks.before op, fun s => ?_⟩
    have gate (clean : outcome den (fun s => g (view s.m)) (op :: ops) s = outcome den (fun s => g (view s.m)) ops (op.spread s))
        (same : (Below.all R (op :: ops) {}).rows = (Below.all R ops {}).rows) :
        ((outcome den (fun s => g (view s.m)) (op :: ops) s : ℚ) : ℝ) = (Below.all R (op :: ops) {}).rows.mean (1 / den) (fun v => (g v : ℝ)) (view (LerProof.Sweep.finish (op :: ops) s).m) := by
      rw [clean, law, same]; rfl
    cases op with
    | noise l =>
      set W := (Below.all R ops {}).rows with hW
      set v := view (LerProof.Sweep.finish ops s).m with hv
      refine Eq.trans ?_ (rate_mean (l.map fun a => (LerProof.Track.effect (Below.all R ops {}).x (Below.all R ops {}).z R a, a.p)) (1 / den) (W.mean (1 / den) (fun v => (g v : ℝ)) v)
        fun e => W.mean (1 / den) (fun v => (g v : ℝ)) (v ^^^ e)).symm
      show ((oneOf den (outcome den (fun s => g (view s.m)) ops) s l 1 : ℚ) : ℝ) = _
      rw [LerProof.Syndromes.oneOf_sum, Rat.cast_add, Rat.cast_mul, Rat.cast_one, one_mul, law s, rsum_cast]
      simp only [List.map_map, Function.comp_def]
      congr 2
      refine List.map_congr_left fun a _ => ?_
      rw [Rat.cast_mul, Rat.cast_sub, law s, law (s.hit a), tracks.hit]
      push_cast; ring
    | _ => exact gate rfl rfl

/-- What a circuit has at its end: each result flips its detectors and observables. -/
theorem Below.expect (C : LerProof.Circuit) (f : ℕ → ℕ → ℚ) : ((C.expect f : ℚ) : ℝ) =
    (Below.all C.turns C.ops {}).rows.mean (1 / C.den) (fun v => (f (v % 2 ^ C.detectors.length) (v / 2 ^ C.detectors.length) : ℝ)) 0 := by
  have h := (Below.law C.seen_views C.den (fun v => f (v % 2 ^ C.detectors.length) (v / 2 ^ C.detectors.length)) C.ops).2 .none
  have start : C.seen (LerProof.Sweep.finish C.ops .none).m = 0 := by rw [LerProof.Sweep.finish_none]; exact C.seen_none
  rw [start] at h
  rw [← h]
  congr 1
  show outcome _ _ _ _ = _
  congr 1; funext s
  have lt := LerProof.Tables.parities_lt s.m C.detectors
  show _ = f (parities s.m (C.detectors ++ C.observables) % _) (parities s.m (C.detectors ++ C.observables) / _)
  rw [LerProof.parities_join, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt lt, Nat.add_mul_div_left _ _ (Nat.two_pow_pos _), Nat.div_eq_of_lt lt, Nat.zero_add]

/-! ### Every share times the same number -/

/-- The same operations, and every fault is `a` times as likely. -/
def scaled (a : ℕ) : LerProof.Op → LerProof.Op
  | .noise l => .noise (l.map fun f => { f with p := a * f.p })
  | op => op

theorem Below.scaled (R : ℕ → ℕ) (a : ℕ) (ops : List LerProof.Op) (t : Below) :
    Below.all R (ops.map (Noise.scaled a)) { t with rows := t.rows.times a } = { Below.all R ops t with rows := (Below.all R ops t).rows.times a } := by
  induction ops with
  | nil => rfl
  | cons op ops ih =>
    show Below.before R _ (Below.all R (ops.map _) _) = _
    rw [ih]
    cases op with
    | noise l => simp only [Noise.scaled, Below.before, Below.all, List.foldr_cons, Shares.times, List.map_cons, List.map_map, Function.comp_def]; rfl
    | _ => rfl

theorem Shares.mean_times (a : ℕ) (u : ℝ) (g : ℕ → ℝ) (W : Shares) (v : ℕ) : (W.times a).mean u g v = W.mean (a * u) g v := by
  induction W generalizing v with
  | nil => rfl
  | cons r W ih =>
    have e : (rate (r.map fun x : ℕ × ℕ => (x.1, a * x.2)) : ℝ) = a * rate r := by
      simp only [rate, List.map_map, Function.comp_def, Nat.cast_list_sum, Nat.cast_mul, List.sum_map_mul_left]
    show (1 - rate _ * u) * Shares.mean u (Shares.times a W) g v + _ = _
    rw [Shares.mean, e, ih, List.map_map]
    simp only [Function.comp_def]
    congr 1
    · ring
    · refine congrArg _ (List.map_congr_left fun x _ => ?_)
      dsimp only
      rw [show Shares.mean u (List.map (fun x => List.map (fun x : ℕ × ℕ => (x.1, a * x.2)) x) W) g (v ^^^ x.1) = _ from ih _]; push_cast; ring

/-! ## The lines of a program as such operations -/

/-- The bases of an error, as bits. -/
def Letter.hasX : Letter → Bool
  | X | Y => true
  | _ => false
def Letter.hasZ : Letter → Bool
  | Z | Y => true
  | _ => false

/-- A rate as a multiple of `t/L`. -/
def shareIn (names : Terms) (L : ℕ) (r : Rate) : ℕ := match r.term names with
  | some (a, b, _) => a * (L / b)
  | none => 0

/-- A word of errors on these qubits. -/
def faultOf (names : Terms) (L : ℕ) (word : List Letter) (qs : List ℕ) (r : Rate) : LerProof.Fault :=
  ⟨shareIn names L r, ((word.zip qs).filter (·.1.hasX)).map (·.2), ((word.zip qs).filter (·.1.hasZ)).map (·.2), []⟩
/-- A line with noise: one operation for each group of qubits. -/
def Instruction.asOps (names : Terms) (L : ℕ) (what : Instruction) (groups : List (List ℕ)) : List LerProof.Op :=
  groups.map fun qs => .noise (what.outcomes.map fun x => faultOf names L x.1 qs x.2)

/-- One operation, where the next result has the number `k`. -/
def opAs : Op → ℕ → List LerProof.Op
  | .gate1 g q, _ => if g.image = [2, 1] then [.H q] else [.S q]
  | .gate2 g a b, _ => if g.image = [5, 2, 4, 10] then [.CX a b] else [.CZ a b]
  | .measure _ [⟨q, x, _⟩], k => if x then [.H q, .M q k, .H q] else [.M q k]
  | .measure _ [⟨a, x, _⟩, ⟨b, _, _⟩], k => if x then [.CX a b, .H a, .M a k, .H a, .CX a b] else [.CX a b, .M b k, .CX a b]
  | .reset a, _ => [.R a.qubit]
  | _, _ => []
/-- `opAs` is about this operation. -/
def canOp : Op → Bool
  | .gate1 g _ => g.image = [2, 1] || g.image = [3, 2]
  | .gate2 g a b => a ≠ b && (g.image = [5, 2, 4, 10] || g.image = [9, 2, 6, 8])
  | .measure _ [⟨_, x, z⟩] => x ≠ z
  | .measure _ [⟨a, x, z⟩, ⟨b, x', z'⟩] => a ≠ b && x ≠ z && x = x' && z = z'
  | .reset _ => true
  | _ => false
def opsAs : List Op → ℕ → List LerProof.Op
  | [], _ => []
  | op :: c, k => opAs op k ++ opsAs c (op.next ⟨k, 0⟩).recs

/-- The results from `k` on: the first one is wrong with this probability, and so on. -/
def wrongs (share k n : ℕ) : List LerProof.Op := (List.range n).map fun i => .noise [⟨share, [], [], [k + i]⟩]

/-- **The lines of a program with noise as the operations of a circuit.**  `S` is what the lines without noise do, and the next result has the number `k`. -/
def asOps (names : Terms) (L : ℕ) : List Noisy → List Step → ℕ → List LerProof.Op
  | [], _, _ => []
  | .noise what groups :: c, S, k => what.asOps names L groups ++ asOps names L c S k
  | .line _ :: c, s :: S, k => opsAs s.first k ++ (opsAs s.second (after s.first ⟨k, 0⟩).recs ++ asOps names L c S (after s.second (after s.first ⟨k, 0⟩)).recs)
  | .reads p _ groups inside :: c, s :: S, k => opsAs s.first k ++ ((p.toList.flatMap fun p => wrongs (shareIn names L p) k groups.length) ++
      ((inside.flatMap fun x => x.1.asOps names L x.2) ++
        (opsAs s.second (after s.first ⟨k, 0⟩).recs ++ asOps names L c S (after s.second (after s.first ⟨k, 0⟩)).recs)))
  | _, _, _ => []

/-- The rates of a line are shares, and together at most `m`.  For `t ≤ α/β` they are probabilities that Stim allows. -/
def Instruction.can (names : Terms) (L m α β : ℕ) (what : Instruction) : Bool :=
  (what.outcomes.all fun x => match x.2.term names with
    | some (_, b, e) => Nat.beq e 1 && Nat.beq (L % b) 0
    | none => false) &&
  (let all := (what.outcomes.map fun x => shareIn names L x.2).sum; decide (all ≤ m ∧ 0 < what.most.2 ∧ all * α * what.most.2 ≤ what.most.1 * (β * L)))
def Rate.can (names : Terms) (L m α β : ℕ) (r : Rate) : Bool := (match r.term names with
    | some (_, b, e) => Nat.beq e 1 && Nat.beq (L % b) 0
    | none => false) && decide (shareIn names L r ≤ m ∧ shareIn names L r * α ≤ β * L)
def measures : List Op → ℕ
  | [] => 0
  | .measure .. :: c => measures c + 1
  | _ :: c => measures c
/-- `asOps` is about these lines. -/
def can (names : Terms) (L m α β : ℕ) : List Noisy → List Step → Bool
  | [], [] => true
  | .noise what _ :: c, S => what.can names L m α β && can names L m α β c S
  | .line _ :: c, s :: S => s.first.all canOp && s.second.all canOp && can names L m α β c S
  | .reads p _ groups inside :: c, s :: S => s.first.all canOp && s.second.all canOp && Nat.beq groups.length (measures s.first) &&
      p.toList.all (·.can names L m α β) && (inside.all fun x => x.1.can names L m α β) && can names L m α β c S
  | _, _ => false

/-! ## What the errors in the program flip -/

/-- At this point of the program an error flips what `t` says, and a result what `R` says. -/
def Shown (R : ℕ → ℕ) (s : Sens) (t : Below) : Prop := (∀ q, s.x.get q = t.x q) ∧ (∀ q, s.z.get q = t.z q) ∧ ∀ i, s.recs.get i = R i

theorem opAs_rows {R : ℕ → ℕ} (op : Op) (k : ℕ) (t : Below) : (Below.all R (opAs op k) t).rows = t.rows := by
  unfold opAs
  split <;> (try split_ifs) <;> rfl

theorem opsAs_rows {R : ℕ → ℕ} (c : List Op) : ∀ (k : ℕ) (t : Below), (Below.all R (opsAs c k) t).rows = t.rows := by
  induction c with
  | nil => exact fun _ _ => rfl
  | cons op c ih => intro k t; rw [opsAs, Below.all_append, opAs_rows, ih]

theorem opAs_right {R : ℕ → ℕ} {D : ℕ} {op : Op} (can : canOp op = true) {p : Pos} {s : Sens} {t : Below} (h : Shown R s t) :
    Shown R (ScalerCore.Clifford.back D op p s) (Below.all R (opAs op p.recs) t) := by
  obtain ⟨x, z, recs⟩ := h
  unfold canOp at can
  split at can
  · next g q =>
    simp only [Bool.or_eq_true, decide_eq_true_eq] at can
    rcases can with e | e <;>
    · refine ⟨fun i => ?_, fun i => ?_, recs⟩ <;>
        simp [ScalerCore.Clifford.back, opAs, e, Below.all, Below.before, bitsBefore, phasesBefore, Sets.get_set, Sens.of₁, xorIf, x, z, Nat.testBit] <;> grind
  · next g a b =>
    simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at can
    obtain ⟨ne, e | e⟩ := can <;>
    · refine ⟨fun i => ?_, fun i => ?_, recs⟩ <;>
        simp [ScalerCore.Clifford.back, opAs, e, Below.all, Below.before, bitsBefore, phasesBefore, Sets.get_set, Sens.of₂, xorIf, x, z, Nat.testBit] <;> grind
  · next q a b =>
    simp only [decide_eq_true_eq] at can
    cases a <;> cases b <;> simp at can <;>
    · refine ⟨fun i => ?_, fun i => ?_, recs⟩ <;>
        simp [ScalerCore.Clifford.back, opAs, Below.all, Below.before, bitsBefore, phasesBefore, Sens.anti, Sets.get_set, x, z, recs] <;> grind
  · next a u v b u' v' =>
    simp only [Bool.and_eq_true, decide_eq_true_eq] at can
    obtain ⟨⟨⟨ne, no⟩, rfl⟩, rfl⟩ := can
    cases u <;> cases v <;> simp at no <;>
    · refine ⟨fun i => ?_, fun i => ?_, recs⟩ <;>
        simp [ScalerCore.Clifford.back, opAs, Below.all, Below.before, bitsBefore, phasesBefore, Sens.anti, Sets.get_set, x, z, recs] <;> grind
  · next a =>
    refine ⟨fun i => ?_, fun i => ?_, recs⟩ <;> simp [ScalerCore.Clifford.back, opAs, Below.all, Below.before, bitsBefore, phasesBefore, Sets.get_set, x, z]
  · cases can

theorem next_recs (op : Op) (p : Pos) : (op.next p).recs = (op.next ⟨p.recs, 0⟩).recs := by cases op <;> rfl
theorem recs_after (c : List Op) (p : Pos) : (after c p).recs = (after c ⟨p.recs, 0⟩).recs := by
  induction c generalizing p with
  | nil => rfl
  | cons op c ih => show (after c (op.next p)).recs = (after c (op.next ⟨p.recs, 0⟩)).recs; rw [ih, next_recs, ← ih]

theorem opsAs_right {R : ℕ → ℕ} {D : ℕ} (c : List Op) (can : c.all canOp = true) : ∀ {p : Pos} {s : Sens} {t : Below}, Shown R s t →
    Shown R (goBack D c p s).2 (Below.all R (opsAs c p.recs) t) ∧ (goBack D c p s).1 = (List.range (measures c)).map fun i => R (p.recs + i) := by
  induction c with
  | nil => exact fun h => ⟨h, rfl⟩
  | cons op c ih =>
    intro p s t h
    rw [List.all_cons, Bool.and_eq_true] at can
    obtain ⟨h1, h2⟩ := ih can.2 (p := op.next p) h
    refine ⟨?_, ?_⟩
    · have : (goBack D (op :: c) p s).2 = ScalerCore.Clifford.back D op p (goBack D c (op.next p) s).2 := rfl
      rw [this, opsAs, Below.all_append, ← next_recs]
      exact opAs_right can.1 h1
    · cases op with
      | measure b P =>
        show (goBack D c _ s).2.recs.get p.recs :: (goBack D c _ s).1 = _
        rw [h1.2.2, h2, measures, List.range_succ_eq_map, List.map_cons, List.map_map]
        refine congrArg _ (List.map_congr_left fun i _ => congrArg R ?_)
        simp only [Op.next]; omega
      | pad v => simp [canOp] at can
      | _ => exact h2

/-- What a word of errors flips is what it flips in the circuit. -/
theorem flips_right {R : ℕ → ℕ} {s : Sens} {t : Below} (h : Shown R s t) (names : Terms) (L : ℕ) (word : List Letter) (qs : List ℕ) (r : Rate) :
    flipsOf s word qs = LerProof.Track.effect t.x t.z R (faultOf names L word qs r) := by
  obtain ⟨x, z, -⟩ := h
  unfold flipsOf faultOf LerProof.Track.effect
  generalize word.zip qs = l
  induction l with
  | nil => rfl
  | cons a l ih =>
    have more (v w : ℕ) (l : List ℕ) : combine t.x (w ^^^ v) l = w ^^^ combine t.x v l := by
      induction l with
      | nil => rfl
      | cons b l ih => rw [combine, combine, ih, ← Nat.xor_assoc, ← Nat.xor_assoc, Nat.xor_comm w]
    simp only [combine] at ih ⊢
    rw [List.foldr_cons, ih]
    rcases a with ⟨a, q⟩
    cases a <;> simp only [Letter.hasX, Letter.hasZ, combine, x, z, more, List.filter_cons, List.map_cons, if_true, Bool.false_eq_true, if_false]
    rw [← Nat.xor_assoc, ← Nat.xor_assoc, Nat.xor_comm (t.x q)]

/-- One operation for each group. -/
theorem noises_right {R : ℕ → ℕ} (l : List (List LerProof.Fault)) (t : Below) : Below.all R (l.map .noise) t =
    { t with rows := l.map (·.map fun a => (LerProof.Track.effect t.x t.z R a, a.p)) ++ t.rows } := by
  induction l with
  | nil => rfl
  | cons a l ih => show Below.before R _ (Below.all R (l.map _) t) = _; rw [ih]; rfl

/-! ## The table of the program is the list of its circuit -/

/-- The rows `T`, before any others, have the shares `W`, before any others. -/
def Adds (names : Terms) (L m α β : ℕ) (T : List Fault) (W : Shares) : Prop := ∀ T' W', (weights names L m α β T').map (·.map (·.2)) = some W' →
  (weights names L m α β (T ++ T')).map (·.map (·.2)) = some (W ++ W')

section
variable {names : Terms} {L m α β : ℕ}

theorem Adds.nil : Adds names L m α β [] [] := fun _ _ h => h
theorem Adds.append {T T' : List Fault} {W W' : Shares} (a : Adds names L m α β T W) (b : Adds names L m α β T' W') : Adds names L m α β (T ++ T') (W ++ W') :=
  fun S V h => by rw [List.append_assoc, List.append_assoc]; exact a _ _ (b _ _ h)
theorem Adds.of_map {B : Type*} {l : List B} {f : B → Fault} {g : B → List (ℕ × ℕ)} (each : ∀ b ∈ l, Adds names L m α β [f b] [g b]) :
    Adds names L m α β (l.map f) (l.map g) := by
  induction l with
  | nil => exact .nil
  | cons b l ih => exact .append (each b (.head _)) (ih fun b hb => each b (.tail _ hb))

theorem setWeights_shares {l : List (ℕ × Rate)} (h : ∀ x ∈ l, ∃ a b, x.2.term names = some (a, b, 1) ∧ L % b = 0) :
    setWeights names L l = some (l.map fun x => (x.1, shareIn names L x.2)) := by
  induction l with
  | nil => rfl
  | cons x l ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at h
    obtain ⟨⟨a, b, e, h0⟩, h⟩ := h
    rw [setWeights, e, ih h]
    simp [h0, shareIn, e]

theorem Adds.one {f : Fault} (h : ∀ x ∈ f.sets, ∃ a b, x.2.term names = some (a, b, 1) ∧ L % b = 0)
    (fits : let all := (f.sets.map fun x => shareIn names L x.2).sum; all ≤ m ∧ 0 < f.most.2 ∧ all * α * f.most.2 ≤ f.most.1 * (β * L)) :
    Adds names L m α β [f] [f.sets.map fun x => (x.1, shareIn names L x.2)] := by
  intro T W hW
  obtain ⟨W', e, rfl⟩ := Option.map_eq_some_iff.1 hW
  show (weights names L m α β (f :: T)).map _ = _
  rw [weights, setWeights_shares h, e]
  have : (List.map (fun x : ℕ × ℕ => x.2) (f.sets.map fun x => (x.1, shareIn names L x.2))) = f.sets.map fun x => shareIn names L x.2 := by rw [List.map_map]; rfl
  simp only [Option.bind_some, this]
  rw [if_pos fits]; rfl

theorem term_can {r : Rate} (h : (match r.term names with | some (_, b, e) => Nat.beq e 1 && Nat.beq (L % b) 0 | none => false) = true) :
    ∃ a b, r.term names = some (a, b, 1) ∧ L % b = 0 := by
  split at h
  · next a b e he => rw [Bool.and_eq_true] at h; obtain rfl := Nat.eq_of_beq_eq_true h.1; exact ⟨a, b, he, Nat.eq_of_beq_eq_true h.2⟩
  · cases h

/-- The errors of one instruction. -/
theorem Instruction.adds {R : ℕ → ℕ} {s : Sens} {t : Below} (h : Shown R s t) {what : Instruction} (can : what.can names L m α β = true) (groups : List (List ℕ))
    {l : List Seen} {gap : Gap} (at_gap : Seen.at l gap = s) (r : ℕ) :
    Adds names L m α β ((what.sources gap groups).map (·.seen l 0 r)) (groups.map fun qs => (what.outcomes.map fun x => faultOf names L x.1 qs x.2).map
      fun a => (LerProof.Track.effect t.x t.z R a, a.p)) := by
  simp only [Instruction.can, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at can
  rw [Instruction.sources, List.map_map]
  refine .of_map fun qs _ => ?_
  have := Adds.one (names := names) (L := L) (m := m) (α := α) (β := β) (f := Source.seen l 0 r (.fault gap qs what.most what.outcomes)) (fun x hx => by
    obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx; exact term_can (can.1 y hy)) (by
    have e : (Source.seen l 0 r (.fault gap qs what.most what.outcomes)).sets.map (fun x => shareIn names L x.2) = what.outcomes.map fun x => shareIn names L x.2 := by
      show List.map _ (List.map _ _) = _; rw [List.map_map]; rfl
    simp only [e]; exact can.2)
  convert this using 2
  show List.map _ (List.map _ _) = List.map _ (List.map _ _)
  rw [List.map_map, List.map_map]
  refine List.map_congr_left fun x _ => Prod.ext ?_ rfl
  show _ = flipsOf (Seen.at l gap) x.1 qs <<< 0
  rw [Nat.shiftLeft_zero, at_gap]; exact (flips_right h names L x.1 qs x.2).symm

/-- The results of a line that are wrong. -/
theorem wrongs_adds {R : ℕ → ℕ} {l : List Seen} {i k n : ℕ} {p : Rate} (t : Below) (can : p.can names L m α β = true) (results : (l.getD i {}).results = (List.range n).map fun j => R (k + j))
    (r : ℕ) (groups : List (List ℕ)) (len : groups.length = n) :
    Adds names L m α β ((groups.zipIdx.map fun x => Source.wrong i x.2 p).map (·.seen l 0 r)) ((List.range n).map fun j => [(⟨shareIn names L p, [], [], [k + j]⟩ : LerProof.Fault)].map
      fun a => (LerProof.Track.effect t.x t.z R a, a.p)) := by
  simp only [Rate.can, Bool.and_eq_true, decide_eq_true_eq] at can
  have e : (groups.zipIdx.map fun x => Source.wrong i x.2 p) = (List.range n).map fun j => Source.wrong i j p := by
    have : (fun x : List ℕ × ℕ => Source.wrong i x.2 p) = (fun j => Source.wrong i j p) ∘ Prod.snd := rfl
    rw [this, ← List.map_map, List.zipIdx_map_snd, len, List.range_eq_range']
  rw [e, List.map_map]
  refine .of_map fun j hj => ?_
  have := Adds.one (names := names) (L := L) (m := m) (α := α) (β := β) (f := Source.seen l 0 r (.wrong i j p)) (fun x hx => by
    rw [List.mem_singleton.1 hx]; exact term_can can.1) (by
    simp only [Source.seen, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero, Nat.mul_one, Nat.one_mul]
    exact ⟨can.2.1, Nat.one_pos, can.2.2⟩)
  refine (congrArg (Adds names L m α β _) ?_).mp this
  refine congrArg (fun v => [[(v, shareIn names L p)]]) ?_
  show Seen.result l i j <<< 0 = _
  rw [Nat.shiftLeft_zero, Seen.result, results, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range (List.mem_range.1 hj)]
  simp [LerProof.Track.effect, combine]

theorem allOps_cons' (s : Step) (S : List Step) (p : Pos) : after (allOps (s :: S)) p = after (allOps S) (after s.second (after s.first p)) := by
  rw [allOps_cons, after_append, after_append]

theorem Below.all_noise {R : ℕ → ℕ} (l : List (List LerProof.Fault)) (t : Below) (W : Shares) (h : l.map (·.map fun a => (LerProof.Track.effect t.x t.z R a, a.p)) = W) :
    Below.all R (l.map .noise) t = { t with rows := W ++ t.rows } := by rw [noises_right, h]

theorem Shown.rows {R : ℕ → ℕ} {s : Sens} {t : Below} (h : Shown R s t) (W : Shares) : Shown R s { t with rows := W } := h

theorem inside_right {R : ℕ → ℕ} {s : Sens} {l : List Seen} {gap : Gap} (at_gap : Seen.at l gap = s) (r : ℕ) (inside : List (Instruction × List (List ℕ)))
    (can : (inside.all fun x => x.1.can names L m α β) = true) : ∀ {t : Below}, Shown R s t →
    ∃ W, Below.all R (inside.flatMap fun x => x.1.asOps names L x.2) t = { t with rows := W ++ t.rows } ∧
      Adds names L m α β ((inside.flatMap fun x => x.1.sources gap x.2).map (·.seen l 0 r)) W := by
  induction inside with
  | nil => exact fun _ => ⟨[], rfl, .nil⟩
  | cons x inside ih =>
    intro t h
    rw [List.all_cons, Bool.and_eq_true] at can
    obtain ⟨W, e, a⟩ := ih can.2 h
    refine ⟨(x.2.map fun qs => (x.1.outcomes.map fun y => faultOf names L y.1 qs y.2).map fun a => (LerProof.Track.effect t.x t.z R a, a.p)) ++ W, ?_, ?_⟩
    rotate_left
    · rw [List.flatMap_cons, List.map_append]
      exact .append (Instruction.adds h can.1 x.2 at_gap r) a
    · rw [List.flatMap_cons, Below.all_append, e]
      have : x.1.asOps names L x.2 = (x.2.map fun qs => x.1.outcomes.map fun y => faultOf names L y.1 qs y.2).map .noise := by rw [List.map_map]; rfl
      rw [this, Below.all_noise _ _ _ rfl, List.map_map, List.append_assoc]; rfl

/-- `rowsOf`, if no source has a report. -/
theorem rowsOf_map (l : List Seen) (r : ℕ) (S : List Source) (h : ∀ s ∈ S, s.report = none) : rowsOf l 0 S r = S.map (·.seen l 0 r) := by
  induction S with
  | nil => rfl
  | cons s S ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at h
    have : s.next r = r := by cases s <;> first | rfl | simp [Source.report] at h
    rw [rowsOf, this, ih h.2]; rfl

/-- **The rows of the program are the shares that the circuit has**, for lines in the middle of a program: `pre` is about the lines before them, and `tail` comes after them. -/
theorem asOps_right {R : ℕ → ℕ} {D : ℕ} {tail : List Op} (c : List Noisy) : ∀ {S : List Step} {p : Pos} {pre : List Seen} {t : Below}, can names L m α β c S = true →
    Shown R (goBack D tail (after (allOps S) p) {}).2 t → t.rows = [] →
    Shown R ((lookTo D tail S p).headD {}).before (Below.all R (asOps names L c S p.recs) t) ∧
    Adds names L m α β ((sources c pre.length).map (·.seen (pre ++ lookTo D tail S p) 0 0)) (Below.all R (asOps names L c S p.recs) t).rows := by
  induction c with
  | nil =>
    intro S p pre t ok h rows
    cases S with
    | nil => exact ⟨h, by show Adds _ _ _ _ _ _ t.rows; rw [rows]; exact .nil⟩
    | cons => cases ok
  | cons x c ih =>
    intro S p pre t ok h rows
    cases x with
    | noise what groups =>
      obtain ⟨h1, h2⟩ := Bool.and_eq_true_iff.1 ok
      obtain ⟨shown, adds⟩ := ih (pre := pre) h2 h rows
      have here : Seen.at (pre ++ lookTo D tail S p) ⟨pre.length, false⟩ = ((lookTo D tail S p).headD {}).before := by
        unfold Seen.at; simp only [Bool.false_eq_true, if_false]
        cases lookTo D tail S p <;> simp
      have e : what.asOps names L groups = (groups.map fun qs => what.outcomes.map fun y => faultOf names L y.1 qs y.2).map .noise := by rw [List.map_map]; rfl
      rw [asOps, Below.all_append, e, Below.all_noise _ _ _ rfl, List.map_map]
      refine ⟨shown, ?_⟩
      rw [sources, List.map_append]
      exact .append (Instruction.adds shown h1 groups here 0) adds
    | line l =>
      cases S with
      | nil => cases ok
      | cons s S =>
        obtain ⟨h1, h2⟩ := Bool.and_eq_true_iff.1 ok
        obtain ⟨c1, c2⟩ := Bool.and_eq_true_iff.1 h1
        rw [allOps_cons'] at h
        have split : pre ++ lookTo D tail (s :: S) p = (pre ++ [(lookTo D tail (s :: S) p).headD {}]) ++ lookTo D tail S (after s.second (after s.first p)) := by
          rw [List.append_assoc]; rfl
        obtain ⟨shown, adds⟩ := ih (pre := pre ++ [(lookTo D tail (s :: S) p).headD {}]) h2 h rows
        obtain ⟨b2, -⟩ := opsAs_right (D := D) s.second c2 (p := after s.first p) shown
        obtain ⟨b1, -⟩ := opsAs_right (D := D) s.first c1 (p := p) b2
        have k1 : (after s.first ⟨p.recs, 0⟩).recs = (after s.first p).recs := (recs_after _ _).symm
        have k2 : (after s.second (after s.first ⟨p.recs, 0⟩)).recs = (after s.second (after s.first p)).recs := by rw [recs_after, k1, ← recs_after]
        rw [asOps, Below.all_append, Below.all_append, k2, k1]
        refine ⟨b1, ?_⟩
        rw [opsAs_rows, opsAs_rows, split, sources]
        rw [List.length_append] at adds; exact adds
    | reads q g groups inside =>
      cases S with
      | nil => cases ok
      | cons s S =>
        obtain ⟨h1, h2⟩ := Bool.and_eq_true_iff.1 ok
        obtain ⟨h1, c4⟩ := Bool.and_eq_true_iff.1 h1
        obtain ⟨h1, c5⟩ := Bool.and_eq_true_iff.1 h1
        obtain ⟨h1, c3⟩ := Bool.and_eq_true_iff.1 h1
        obtain ⟨c1, c2⟩ := Bool.and_eq_true_iff.1 h1
        rw [allOps_cons'] at h
        have split : pre ++ lookTo D tail (s :: S) p = (pre ++ [(lookTo D tail (s :: S) p).headD {}]) ++ lookTo D tail S (after s.second (after s.first p)) := by
          rw [List.append_assoc]; rfl
        obtain ⟨shown, adds⟩ := ih (pre := pre ++ [(lookTo D tail (s :: S) p).headD {}]) h2 h rows
        obtain ⟨b2, -⟩ := opsAs_right (D := D) s.second c2 (p := after s.first p) shown
        have k1 : (after s.first ⟨p.recs, 0⟩).recs = (after s.first p).recs := (recs_after _ _).symm
        have k2 : (after s.second (after s.first ⟨p.recs, 0⟩)).recs = (after s.second (after s.first p)).recs := by rw [recs_after, k1, ← recs_after]
        rw [asOps, Below.all_append, Below.all_append, Below.all_append, Below.all_append, k2, k1]
        have there : Seen.at (pre ++ lookTo D tail (s :: S) p) ⟨pre.length, true⟩ = (goBack D s.second (after s.first p) ((lookTo D tail S (after s.second (after s.first p))).headD {}).before).2 := by
          unfold Seen.at; simp only [if_true]
          rw [List.getD_eq_getElem?_getD, List.getElem?_append_right (Nat.le_refl _), Nat.sub_self]; rfl
        obtain ⟨W, e, a⟩ := inside_right there 0 inside c4 b2
        have b3 : Shown R (goBack D s.second (after s.first p) ((lookTo D tail S (after s.second (after s.first p))).headD {}).before).2
          (Below.all R (inside.flatMap fun x => x.1.asOps names L x.2) (Below.all R (opsAs s.second (after s.first p).recs) (Below.all R (asOps names L c S (after s.second (after s.first p)).recs) t))) := by
          rw [e]; exact b2
        have row : (Below.all R (inside.flatMap fun x => x.1.asOps names L x.2) (Below.all R (opsAs s.second (after s.first p).recs)
          (Below.all R (asOps names L c S (after s.second (after s.first p)).recs) t))).rows = W ++ (Below.all R (asOps names L c S (after s.second (after s.first p)).recs) t).rows := by
          rw [e]; exact congrArg (W ++ ·) (opsAs_rows _ _ _)
        generalize Below.all R (inside.flatMap fun x => x.1.asOps names L x.2) (Below.all R (opsAs s.second (after s.first p).recs)
          (Below.all R (asOps names L c S (after s.second (after s.first p)).recs) t)) = t3 at b3 row
        obtain ⟨b1, results⟩ := opsAs_right (D := D) s.first c1 (p := p) b3
        have results : ((pre ++ lookTo D tail (s :: S) p).getD pre.length {}).results = (List.range (measures s.first)).map fun j => R (p.recs + j) := by
          rw [List.getD_eq_getElem?_getD, List.getElem?_append_right (Nat.le_refl _), Nat.sub_self]; exact results
        rw [sources, List.map_append, List.map_append]
        rw [List.length_append] at adds
        have rest : Adds names L m α β ((inside.flatMap fun x => x.1.sources ⟨pre.length, true⟩ x.2).map (·.seen (pre ++ lookTo D tail (s :: S) p) 0 0) ++
            (sources c (pre.length + 1)).map (·.seen (pre ++ lookTo D tail (s :: S) p) 0 0)) t3.rows := by rw [row, split]; rw [split] at a; exact .append a adds
        rw [opsAs_rows]
        cases q with
        | none => exact ⟨b1, rest⟩
        | some q =>
          have w : (some q).toList.flatMap (fun p' => wrongs (shareIn names L p') p.recs groups.length) =
              ((List.range groups.length).map fun j => [(⟨shareIn names L q, [], [], [p.recs + j]⟩ : LerProof.Fault)]).map .noise := by
            rw [List.map_map]; exact List.append_nil _
          rw [w, Below.all_noise _ _ _ rfl]
          refine ⟨(opsAs_right (D := D) s.first c1 (p := p) (Shown.rows b3 _)).1, ?_⟩
          rw [List.map_map, List.append_assoc]
          have o : (some q).toList.flatMap (fun p' => groups.zipIdx.map fun x => Source.wrong pre.length x.2 p') = groups.zipIdx.map fun x => Source.wrong pre.length x.2 q := List.append_nil _
          rw [o]
          exact .append (wrongs_adds t3 (by simpa using c5) (by rw [Nat.eq_of_beq_eq_true c3]; exact results) 0 groups rfl) rest
    | uniform => cases S <;> cases ok
    | erase => cases S <;> cases ok
end

/-! ## What is asked at the end -/

/-- What the result `i` flips, if these are the sets of results for the decoder and for the parts of the event. -/
def flippedAt (bits parts : List (List ℕ)) (i : ℕ) : ℕ := parities (fun k => decide (k = i)) (bits ++ parts)

theorem look_get (n : ℕ) (v i : ℕ) (ks : List ℕ) (small : ∀ k ∈ ks, k < n) (s : Sens) :
    (s.look n (ks.map (n - ·)) v).recs.get i = s.recs.get i ^^^ if ks.foldr (fun k b => decide (k = i) ^^ b) false then v else 0 := by
  induction ks with
  | nil => simp [Sens.look]
  | cons k ks ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at small
    have ih := ih small.2
    simp only [Sens.look, List.map_cons, List.foldr_cons, Sets.get_set] at ih ⊢
    rw [show n - (n - k) = k by omega]
    by_cases e : i = k
    · subst e
      have both (w : ℕ) (a b : Bool) (one : a = true) : v ^^^ (w ^^^ if b = true then v else 0) = w ^^^ if (a ^^ b) = true then v else 0 := by
        subst one; cases b
        · simp [Nat.xor_comm]
        · rw [if_pos rfl, Nat.xor_comm w, ← Nat.xor_assoc, Nat.xor_self]; simp
      rw [if_pos rfl, ih]; exact both _ _ _ (decide_eq_true rfl)
    · rw [if_neg e, ih]; simp [Ne.symm e]

theorem parities_step (m : ℕ → Bool) (l : List ℕ) (L : List (List ℕ)) (j : ℕ) :
    parities m (l :: L) <<< j = (if l.foldr (fun i b => m i ^^ b) false then 1 <<< j else 0) ^^^ parities m L <<< (j + 1) := by
  refine Nat.eq_of_testBit_eq fun i => ?_
  rw [parities, Nat.testBit_xor, Nat.testBit_shiftLeft, Nat.testBit_shiftLeft]
  rcases Nat.lt_trichotomy i j with h | rfl | h
  · have : (if l.foldr (fun i b => m i ^^ b) false then 1 <<< j else 0).testBit i = false := by
      split_ifs
      · rw [Nat.testBit_shiftLeft]; simp [Nat.not_le.2 h]
      · simp
    simp [Nat.not_le.2 h, this]; omega
  · have : ¬ i + 1 ≤ i := by omega
    split_ifs <;> simp [Nat.testBit_shiftLeft, Nat.testBit_zero, Nat.add_mod]
  · obtain ⟨k, rfl⟩ : ∃ k, i = j + 1 + k := ⟨i - (j + 1), by omega⟩
    have e : j + 1 + k - j = k + 1 := by omega
    have : (if l.foldr (fun i b => m i ^^ b) false then 1 <<< j else 0).testBit (j + 1 + k) = false := by
      split_ifs
      · rw [Nat.testBit_shiftLeft, e]; simp [Nat.testBit_succ]
      · simp
    rw [this, e, Nat.testBit_succ, show j + 1 + k - (j + 1) = k by omega]
    have : ((if l.foldr (fun i b => m i ^^ b) false then 1 else 0) + 2 * parities m L) / 2 = parities m L := by split_ifs <;> omega
    rw [this]; simp; omega

/-- **What the end says about the results**, if no operators are measured there. -/
theorem asking_shown {L L' : List (List ℕ)} {n D : ℕ} (hD : D = L.length) (h : ∀ l ∈ L, ∀ k ∈ l, k < n) (h' : ∀ l ∈ L', ∀ k ∈ l, k < n) :
    Shown (flippedAt L L') (goBack D (asking (L.map fun l => l.map (n - ·)) (L'.map fun l => l.map (n - ·))) ⟨n, 0⟩ {}).2 {} := by
  have second : ∀ (L' : List (List ℕ)), (∀ l ∈ L', ∀ k ∈ l, k < n) → ∀ j d, let s := (goBack D (((L'.map fun l => l.map (n - ·)).zipIdx j).map fun x => .observable x.2 x.1 []) ⟨n, d⟩ {}).2
      (∀ q, s.x.get q = 0) ∧ (∀ q, s.z.get q = 0) ∧ ∀ i, s.recs.get i = parities (fun k => decide (k = i)) L' <<< (D + j) := by
    intro L' h'
    induction L' with
    | nil => intro j d; simp [goBack, parities]
    | cons l L' ih =>
      simp only [List.mem_cons, forall_eq_or_imp] at h'
      intro j d
      obtain ⟨x, z, recs⟩ := ih h'.2 (j + 1) d
      refine ⟨x, z, fun i => ?_⟩
      show ((goBack D _ ⟨n, d⟩ {}).2.look n (l.map (n - ·)) (1 <<< (D + j))).recs.get i = _
      rw [look_get _ _ _ _ h'.1, parities_step, Nat.xor_comm]
      exact congrArg _ (recs i)
  have first : ∀ (L : List (List ℕ)), (∀ l ∈ L, ∀ k ∈ l, k < n) → ∀ d, d + L.length = D → let s := (goBack D (asking (L.map fun l => l.map (n - ·)) (L'.map fun l => l.map (n - ·))) ⟨n, d⟩ {}).2
      (∀ q, s.x.get q = 0) ∧ (∀ q, s.z.get q = 0) ∧ ∀ i, s.recs.get i = parities (fun k => decide (k = i)) (L ++ L') <<< d := by
    intro L h
    induction L with
    | nil => intro d e; obtain rfl : d = D := e; exact second L' h' 0 d
    | cons l L ih =>
      simp only [List.mem_cons, forall_eq_or_imp] at h
      intro d e
      obtain ⟨x, z, recs⟩ := ih h.2 (d + 1) (by rw [List.length_cons] at e; omega)
      refine ⟨x, z, fun i => ?_⟩
      show ((goBack D _ ⟨n, d + 1⟩ {}).2.look n (l.map (n - ·)) (1 <<< d)).recs.get i = _
      rw [look_get _ _ _ _ h.1, List.cons_append, parities_step, Nat.xor_comm]
      exact congrArg _ (recs i)
  obtain ⟨x, z, recs⟩ := first L h 0 (by omega)
  exact ⟨x, z, fun i => (recs i).trans Nat.shiftLeft_zero⟩

/-! ## The bridge -/

/-- **The circuit that the lines of a program are**: `c` is what they do without noise, the first result has the number `k`, the decoder gets the bits of the assertion, and the observables are the parts
of its event.  Each error has `a` shares of `1/den`. -/
def Asked.circuit (A : Asked) (names : Terms) (L : ℕ) (circuit : List Noisy) (c : List Step) (k a den : ℕ) : LerProof.Circuit :=
  ⟨den, (asOps names L circuit c k).map (scaled a), A.bits, A.parts.map (·.results)⟩

theorem setWeights_sets {names : Terms} {L : ℕ} {l : List (ℕ × Rate)} {W : List (ℕ × ℕ)} (h : setWeights names L l = some W) : W.map (·.1) = l.map (·.1) := by
  induction l generalizing W with
  | nil => obtain rfl := Option.some.inj h; rfl
  | cons s l ih =>
    simp only [setWeights, Option.bind_eq_some_iff] at h
    obtain ⟨x, -, l', h2, h⟩ := h
    split_ifs at h
    obtain rfl := Option.some.inj h
    rw [List.map_cons, List.map_cons, ih h2]

theorem weights_sets {names : Terms} {L m α β : ℕ} {T : List Fault} {W : List (ℕ × List (ℕ × ℕ))} (h : weights names L m α β T = some W) :
    W.map (·.2.map (·.1)) = T.map (·.sets.map (·.1)) := by
  induction T generalizing W with
  | nil => obtain rfl := Option.some.inj h; rfl
  | cons r T ih =>
    simp only [weights, Option.bind_eq_some_iff] at h
    obtain ⟨l, h1, W', h2, h⟩ := h
    split_ifs at h
    obtain rfl := Option.some.inj h
    rw [List.map_cons, List.map_cons, ih h2]
    exact congrArg (· :: _) (setWeights_sets h1)

/-- All numbers are small. -/
def Below.Small (B : ℕ) (t : Below) : Prop := (∀ q, t.x q < 2 ^ B) ∧ (∀ q, t.z q < 2 ^ B) ∧ ∀ r ∈ t.rows, ∀ x ∈ r, x.1 < 2 ^ B

theorem Below.small {R : ℕ → ℕ} {B : ℕ} (hR : ∀ i, R i < 2 ^ B) (ops : List LerProof.Op) {t : Below} (h : t.Small B) : (Below.all R ops t).Small B := by
  induction ops with
  | nil => exact h
  | cons op ops ih =>
    obtain ⟨x, z, rows⟩ := ih
    have some (F : ℕ → ℕ) (hF : ∀ q, F q < 2 ^ B) (v : ℕ) (hv : v < 2 ^ B) (l : List ℕ) : combine F v l < 2 ^ B := by
      induction l with
      | nil => exact hv
      | cons j l ih => exact Nat.xor_lt_two_pow (hF j) ih
    refine ⟨fun q => ?_, fun q => ?_, ?_⟩
    · show bitsBefore _ _ _ op q < _
      cases op <;> simp only [bitsBefore] <;> (repeat' split) <;>
        (first | exact x _ | exact z _ | exact Nat.two_pow_pos _ | exact Nat.xor_lt_two_pow (x _) (z _) | exact Nat.xor_lt_two_pow (x _) (x _) | exact Nat.xor_lt_two_pow (x _) (hR _))
    · show phasesBefore _ _ op q < _
      cases op <;> simp only [phasesBefore] <;> (repeat' split) <;> first | exact x _ | exact z _ | exact Nat.two_pow_pos _ | exact Nat.xor_lt_two_pow (z _) (z _)
    · cases op with
      | noise l =>
        intro r hr
        rcases List.mem_cons.1 hr with rfl | hr
        · intro y hy
          obtain ⟨a, -, rfl⟩ := List.mem_map.1 hy
          exact some _ x _ (some _ z _ (some _ hR _ (Nat.two_pow_pos _) _) _) _
        · exact rows r hr
      | _ => exact rows

theorem after_pads (l : List Op) (h : ∀ op ∈ l, ∃ v, op = .pad v) : ∀ p : Pos, after l p = ⟨p.recs + l.length, p.dets⟩ := by
  induction l with
  | nil => exact fun _ => rfl
  | cons op l ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at h
    obtain ⟨⟨v, rfl⟩, h⟩ := h
    intro p; show after l (Op.next (.pad v) p) = _
    rw [ih h]; simp [Op.next]; omega

theorem plain_dets (c : List Op) (h : ∀ op ∈ c, plain op = true) : ∀ p : Pos, (after c p).dets = p.dets := by
  induction c with
  | nil => exact fun _ => rfl
  | cons op c ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at h
    intro p; show (after c (op.next p)).dets = _
    rw [ih h.2]; cases op <;> first | rfl | simp [plain] at h

/-- **The table of the program has the shares of the circuit.** -/
theorem Asked.shares {A : Asked} {n : ℕ} {start : Start} {given : List (List Op)} {circuit : List Noisy} {T : List Fault} {c : List Step} {names : Terms} {L m α β : ℕ}
    (hc : steps given (clean circuit) = some c) (table : A.table n start given circuit [] = some T) (ok : can names L m α β circuit c = true)
    (range : 0 < L ∧ 0 < β ∧ m * α ≤ β * L) : sharesOf T (A.bits.length + A.parts.length) names L m α β =
      some (Below.all (A.circuit names L circuit c start.length 1 L).turns (asOps names L circuit c start.length) {}).rows := by
  unfold Asked.table at table
  rw [hc, Option.bind_some] at table
  dsimp only at table
  split_ifs at table with h
  obtain rfl := Option.some.inj table
  obtain ⟨-, hp, -, fits, -, silent, -⟩ := h
  have first : after (start.map fun x => (.pad x.2 : Op)) = ⟨start.length, 0⟩ := by
    rw [after_pads _ fun op hop => by obtain ⟨x, -, rfl⟩ := List.mem_map.1 hop; exact ⟨_, rfl⟩]; simp
  set base := (after (start.map (fun x => (.pad x.2 : Op)) ++ allOps c)).recs with hbase
  have last : after (allOps c) ⟨start.length, 0⟩ = ⟨base, 0⟩ := by
    have : (after (allOps c) ⟨start.length, 0⟩).dets = 0 := plain_dets _ hp _
    have whole (q : Pos) (h : q.dets = 0) : q = ⟨q.recs, 0⟩ := by cases q; cases h; rfl
    rw [hbase, after_append, first]; exact whole _ this
  simp only [Asked.fits, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, List.length_nil, Nat.not_lt_zero] at fits
  have none : ∀ u ∈ A.parts, u.operators = [] := fun u hu => List.eq_nil_iff_forall_not_mem.2 fun i hi => (fits.2 u hu).1 i hi
  have tail : A.tail [] base = asking (A.bits.map fun l => l.map (base - ·)) ((A.parts.map (·.results)).map fun l => l.map (base - ·)) := by
    unfold Asked.tail
    simp only [List.map_nil, List.nil_append, List.length_nil, Nat.add_zero, List.map_map]
    congr 1
    exact List.map_congr_left fun u hu => by simp [none u hu]
  have shown := asking_shown (L := A.bits) (L' := A.parts.map (·.results)) (n := base) rfl (fun l hl k hk => fits.1 l hl k hk) (fun l hl k hk => by
    obtain ⟨u, hu, rfl⟩ := List.mem_map.1 hl; exact (fits.2 u hu).2 k hk)
  rw [← tail, ← last] at shown
  have adds := (asOps_right (names := names) (L := L) (m := m) (α := α) (β := β) (D := A.bits.length) (pre := []) (tail := A.tail [] base) circuit ok shown rfl).2 [] [] rfl
  rw [List.append_nil, List.append_nil, List.nil_append, List.length_nil] at adds
  have small : (Below.all (flippedAt A.bits (A.parts.map (·.results))) (asOps names L circuit c start.length) {}).Small (A.bits.length + A.parts.length) :=
    Below.small (fun i => by have := LerProof.Tables.parities_lt (fun k => decide (k = i)) (A.bits ++ A.parts.map (·.results)); rwa [List.length_append, List.length_map] at this) _
      ⟨fun _ => Nat.two_pow_pos _, fun _ => Nat.two_pow_pos _, fun _ h => absurd h List.not_mem_nil⟩
  have same : rowsOf (lookTo A.bits.length (A.tail [] base) c (after (start.map fun x => (.pad x.2 : Op)))) 0 (sources circuit) 0 =
      (sources circuit).map (·.seen (lookTo A.bits.length (A.tail [] base) c ⟨start.length, 0⟩) 0 0) := by
    rw [first]
    refine rowsOf_map _ 0 _ fun s hs => ?_
    rw [reports, List.isEmpty_iff, List.filterMap_eq_nil_iff] at silent
    exact silent s hs
  rw [same]
  refine (if_pos ⟨?_, range⟩).trans adds
  · obtain ⟨W, hW, e⟩ := Option.map_eq_some_iff.1 adds
    intro r hr x hx
    have : r.sets.map (·.1) ∈ W.map (·.2.map (·.1)) := by rw [weights_sets hW]; exact List.mem_map.2 ⟨r, hr, rfl⟩
    obtain ⟨w, hw, e'⟩ := List.mem_map.1 this
    have : x.1 ∈ w.2.map (·.1) := by rw [e']; exact List.mem_map_of_mem hx
    obtain ⟨y, hy, e''⟩ := List.mem_map.1 this
    rw [← e'']
    exact small.2.2 w.2 (e ▸ List.mem_map_of_mem hw) y hy

/-- For a fraction, the probability in the circuit is the one of the list. -/
theorem Asked.circuit_expect (A : Asked) (names : Terms) (L : ℕ) (circuit : List Noisy) (c : List Step) (k a den : ℕ) (f : ℕ → ℕ → ℚ) :
    (((A.circuit names L circuit c k a den).expect f : ℚ) : ℝ) = (Below.all (A.circuit names L circuit c k 1 L).turns (asOps names L circuit c k) {}).rows.mean (a / den)
      (fun v => (f (v % 2 ^ A.bits.length) (v / 2 ^ A.bits.length) : ℝ)) 0 := by
  rw [Below.expect]
  have := Below.scaled (A.circuit names L circuit c k a den).turns a (asOps names L circuit c k) {}
  show (Below.all _ ((asOps names L circuit c k).map (Noise.scaled a)) {}).rows.mean _ _ _ = _
  rw [show Below.all (A.circuit names L circuit c k a den).turns ((asOps names L circuit c k).map (Noise.scaled a)) {} = _ from this]
  dsimp only
  rw [Shares.mean_times]
  show Shares.mean ((a : ℝ) * (1 / (den : ℝ))) _ _ _ = _
  rw [mul_one_div]; rfl

theorem Shares.mean_neg {u : ℝ} (W : Shares) (g : ℕ → ℝ) (v : ℕ) : W.mean u (fun v => -g v) v = -W.mean u g v := by
  induction W generalizing v with
  | nil => rfl
  | cons r W ih =>
    have neg (F : ℕ × ℕ → ℝ) : (r.map fun x => -F x).sum = -(r.map F).sum := by
      induction r with
      | nil => simp
      | cons a r ih => simp only [List.map_cons, List.sum_cons, ih]; ring
    simp only [Shares.mean, ih, mul_neg, neg]; ring

/-- **The bridge.**  An event about the bits of the decoder and the values at the end.  If a theorem about the circuit bounds it for all fractions, by a continuous function, then this is the
bound for the program with its noise: for every real `t` up to `t₀ = α/β`. -/
theorem Asked.bridge {A : Asked} {M : Model} {data : Data} {resting : List ℕ} {n : ℕ} {start : Start} {given : List (List Op)} {circuit : List Noisy} {T : List Fault} {c : List Step}
    {names : Terms} {L m α β : ℕ} {φ : ℕ → ℕ → Bool} (hM : M.IsNoiseOf data resting circuit) (hc : steps given (clean circuit) = some c)
    (table : A.table n start given circuit [] = some T) (quiet : A.Quiet n start c []) (ok : can names L m α β circuit c = true)
    (range : 0 < L ∧ 0 < β ∧ m * α ≤ β * L) (pos : 0 < α) {G : ℝ → ℝ} (hG : Continuous G) {s : Sign}
    (every : ∀ a b : ℕ, 0 < b → (a : ℝ) / b ≤ α / β →
      s.Holds (((A.circuit names L circuit c start.length a (b * L)).expect fun d x => if φ d x then 1 else 0 : ℚ) : ℝ) (G (a / b)))
    {V : Values} (hV : data.Fits V) {t : ℝ} (hn : names.Right (M.values V) t) (h0 : 0 ≤ t) (h1 : t ≤ α / β) :
    M.Ends resting n start given circuit V [] (A.tells φ) s (G t) := by
  have told := Model.told_at φ hM table (fun c' hc' => by obtain rfl := Option.some.inj (hc.symm.trans hc'); exact quiet) (Asked.shares hc table ok range) hV hn h0 h1
  refine told.of_eq ?_
  set W := (Below.all (A.circuit names L circuit c start.length 1 L).turns (asOps names L circuit c start.length) {}).rows
  set g : ℕ → ℝ := fun v => if A.reads φ v then 1 else 0 with hg
  have hL : (0 : ℝ) < L := by exact_mod_cast range.1
  have hβ : (0 : ℝ) < β := by exact_mod_cast range.2.1
  have hα : (0 : ℝ) < α := by exact_mod_cast pos
  have each : ∀ a b : ℕ, 0 < b → (a : ℝ) / b ≤ α / β / L → s.Holds (W.mean ((a : ℝ) / b) g 0) (G (L * (a / b))) := fun a b hb le => by
    have hb' : (0 : ℝ) < b := by exact_mod_cast hb
    have e : ((L * a : ℕ) : ℝ) / b = L * (a / b) := by push_cast; ring
    have := every (L * a) b hb (by rw [e]; rwa [le_div_iff₀ hL, mul_comm] at le)
    rw [Asked.circuit_expect, e] at this
    have e' : ((L * a : ℕ) : ℝ) / ((b * L : ℕ) : ℝ) = a / b := by push_cast; field_simp
    rw [e'] at this
    convert this using 2
    funext v; simp only [hg, Asked.reads]; split_ifs <;> simp
  have small : t / L ≤ α / β / L := div_le_div_of_nonneg_right h1 hL.le
  have hG' : Continuous fun u : ℝ => G (L * u) := hG.comp (continuous_const.mul continuous_id)
  have eG : G t = G (L * (t / L)) := by congr 1; field_simp
  have u0 : 0 ≤ t / L := div_nonneg h0 hL.le
  have top : (0 : ℝ) < α / β / L := by positivity
  have up : ∀ (g : ℕ → ℝ) (H : ℝ → ℝ), Continuous H → (∀ a b : ℕ, 0 < b → (a : ℝ) / b ≤ α / β / L → W.mean ((a : ℝ) / b) g 0 ≤ H (a / b)) → W.mean (t / L) g 0 ≤ H (t / L) :=
    fun g H hH every => Shares.dense top hH every u0 small
  have low : (∀ a b : ℕ, 0 < b → (a : ℝ) / b ≤ α / β / L → G (L * (a / b)) ≤ W.mean ((a : ℝ) / b) g 0) → G (L * (t / L)) ≤ W.mean (t / L) g 0 := fun every => by
    have := up (fun v => -g v) (fun u => -G (L * u)) hG'.neg fun a b hb le => by rw [Shares.mean_neg]; exact neg_le_neg (every a b hb le)
    rw [Shares.mean_neg] at this; exact neg_le_neg_iff.1 this
  rw [eG]
  cases s with
  | le => exact up g _ hG' each
  | ge => exact low each
  | eq => exact le_antisymm (up g _ hG' fun a b hb le => (each a b hb le).le) (low fun a b hb le => (each a b hb le).ge)
end LogicalQ.Noise
