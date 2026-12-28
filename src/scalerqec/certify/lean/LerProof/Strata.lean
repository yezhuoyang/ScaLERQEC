import LerProof.Sampled
import LerProof.Exact
import LerProof.Weaker
/-!
# Few faults by proof, many faults by samples

If faults are rare, almost all shots of an ordinary sample are wasted on runs without a problem.  A certificate for the
circuit helps: `Circuit.Corrects D (t - 1)` says that the decoder `D` never fails with fewer than `t` faults.  So it has to
be tried only on runs with `t` faults or more.  There it fails at the rate `rateFrom D t`, which is much larger than the
logical error rate:

    C.ler D = C.many t * C.rateFrom D t

The probability `many t` of `t` faults or more follows from the circuit, so only the rate has to be estimated.  The number of
faults is the number of operations `noise` at which a fault occurs, as in `Runs`.

* `outcomeFrom` is the part of `outcome` that comes from the runs with `t` faults or more.  `Circuit.many`, `Circuit.given`
  and `Circuit.rateFrom` are defined with it, and `Circuit.ler_eq_many` is the equation above.
* `manyOk` lets the kernel compute a limit for `many t`.
* `Circuit.stratified` is the result: if the logical error rate were larger than `hi`, then so few failures would have had a
  probability of at most `δ`.
* `Circuit.Below.corrects` carries `Corrects` over to a circuit with other noise, weaker or stronger.

Two more theorems tell what this is worth.

* `Circuit.shots_atMost_given` says that `atMost (C.rateFrom D t) n k` is the probability of at most `k` failures in `n`
  independent runs under the condition that `t` faults or more occur.
* `Circuit.confidence_given`: a tool that finds `hi` in this way after each sample, whatever its result was, reports a number
  below the logical error rate with a probability of at most `δ`.

That the runs were independent and drawn under this condition, and how many failures there were, cannot be proved here.
-/
namespace LerProof
open DecoderProof

/-! ## Runs with many faults -/

/-- The probability that none of the listed faults occurs, where at most one of them can. -/
def noneOf (den : Nat) (l : List Fault) : Rat := 1 - ((l.map Fault.p).sum : Nat) / (den : Rat)

/-- The part of `outcome den f ops s` that comes from the runs with `t` faults or more: the sum over these runs of the
probability of the run times the value of `f` at its end.  Each fault reduces the number `t` of those that are still needed. -/
def outcomeFrom (den : Nat) (f : PauliFrame → Rat) : List Op → PauliFrame → Nat → Rat
  | [], s, 0 => f s
  | [], _, _ + 1 => 0
  | .noise l :: ops, s, t =>
    noneOf den l * outcomeFrom den f ops s t + rsum l fun a => (a.p : Rat) / den * outcomeFrom den f ops (s.hit a) (t - 1)
  | op :: ops, s, t => outcomeFrom den f ops (op.spread s) t

/-- The two semantics of a noisy operation. -/
theorem oneOf_eq (den : Nat) (f : PauliFrame → Rat) (s : PauliFrame) (l : List Fault) (rest : Rat) :
    oneOf den f s l rest = (rest - ((l.map Fault.p).sum : Nat) / (den : Rat)) * f s
      + rsum l fun a => (a.p : Rat) / den * f (s.hit a) := by
  induction l generalizing rest with
  | nil => simp [oneOf, Rat.div_def, Rat.zero_mul]; grind
  | cons a l ih =>
    rw [oneOf, ih, rsum_cons, List.map_cons, List.sum_cons, Rat.natCast_add, Rat.div_def (_ + _), Rat.add_mul]
    simp only [Rat.div_def]; grind

/-- **Nothing is lost** if the value is zero after each run with fewer than `t` faults. -/
theorem outcomeFrom_eq {den : Nat} {f : PauliFrame → Rat} {ops : List Op} {s : PauliFrame} {t : Nat}
    (few : ∀ k < t, ∀ s', Runs ops s k s' → f s' = 0) : outcomeFrom den f ops s t = outcome den f ops s := by
  induction ops generalizing s t with
  | nil =>
    cases t with
    | zero => rfl
    | succ t => exact (few 0 (Nat.succ_pos t) s (.done s)).symm
  | cons op ops ih =>
    cases op with
    | noise l =>
      have hit : rsum l (fun a => (a.p : Rat) / den * outcomeFrom den f ops (s.hit a) (t - 1)) =
          rsum l fun a => (a.p : Rat) / den * outcome den f ops (s.hit a) := rsum_congr fun a ha => by
        by_cases hp : a.p = 0
        · rw [hp]; simp [Rat.div_def, Rat.zero_mul]
        · exact congrArg _ (ih fun k hk s' run => few (k + 1) (by omega) s' (.fault ha (Nat.pos_of_ne_zero hp) run))
      have now : outcomeFrom den f ops s t = outcome den f ops s := ih fun k hk s' run => few k hk s' (.step run)
      rw [outcomeFrom, outcome, oneOf_eq, hit, now]; rfl
    | _ => exact ih fun k hk s' run => few k hk s' (.step run)

/-- Expected values are linear. -/
private theorem outcomeFrom_linear (den : Nat) (g : PauliFrame → Rat) (x y : Rat) (ops : List Op) (s : PauliFrame)
    (t : Nat) : outcomeFrom den (fun s => x * g s + y) ops s t =
      x * outcomeFrom den g ops s t + y * outcomeFrom den (fun _ => 1) ops s t := by
  induction ops generalizing s t with
  | nil => cases t <;> simp only [outcomeFrom] <;> grind
  | cons op ops ih =>
    cases op with
    | noise l =>
      have (a : Fault) : (a.p : Rat) / den * outcomeFrom den (fun s => x * g s + y) ops (s.hit a) (t - 1) =
          x * ((a.p : Rat) / den * outcomeFrom den g ops (s.hit a) (t - 1)) +
            y * ((a.p : Rat) / den * outcomeFrom den (fun _ => 1) ops (s.hit a) (t - 1)) := by rw [ih]; grind
      simp only [outcomeFrom, ih s, this, rsum_add, rsum_mul]; grind
    | _ => exact ih _ _

/-- The probabilities in the operations are proper. -/
private def Fair (den : Nat) (ops : List Op) : Prop := 0 < den ∧ ∀ l, .noise l ∈ ops → (l.map Fault.p).sum ≤ den

private theorem Fair.tail {den : Nat} {op : Op} {ops : List Op} (h : Fair den (op :: ops)) : Fair den ops :=
  ⟨h.1, fun l hl => h.2 l (List.mem_cons_of_mem _ hl)⟩

private theorem Fair.none {den : Nat} {l : List Fault} {ops : List Op} (h : Fair den (.noise l :: ops)) :
    0 ≤ noneOf den l := by
  have := ratio_unit h.1 (h.2 l List.mem_cons_self)
  rw [noneOf]; grind

/-- Larger values have a larger expected value. -/
private theorem outcomeFrom_mono {den : Nat} {g h : PauliFrame → Rat} (le : ∀ s, g s ≤ h s) {ops : List Op}
    (fair : Fair den ops) (s : PauliFrame) (t : Nat) : outcomeFrom den g ops s t ≤ outcomeFrom den h ops s t := by
  induction ops generalizing s t with
  | nil =>
    cases t with
    | zero => exact le s
    | succ t => exact Rat.le_refl
  | cons op ops ih =>
    cases op with
    | noise l =>
      have now := Rat.mul_le_mul_of_nonneg_left (ih fair.tail s t) fair.none
      have hit := rsum_le (l := l) fun a _ =>
        Rat.mul_le_mul_of_nonneg_left (ih fair.tail (s.hit a) (t - 1)) (ratio_nonneg a.p den)
      simp only [outcomeFrom]; grind
    | _ => exact ih fair.tail _ _

namespace Circuit
variable {C : Circuit} {D : Nat → Nat}

/-- The probability that `t` faults or more occur in a run of the circuit.  A fault is an operation `noise` at which one of
its faults occurs. -/
def many (C : Circuit) (t : Nat) : Rat := outcomeFrom C.den (fun _ => 1) C.ops .none t

/-- Expected value of `f` at the end of a run, under the condition that `t` faults or more occur.  It is zero if this is
impossible. -/
def given (C : Circuit) (t : Nat) (f : PauliFrame → Rat) : Rat := outcomeFrom C.den f C.ops .none t / C.many t

/-- The failure rate of the decoder `D` under the condition that `t` faults or more occur, compare `Circuit.ler`. -/
def rateFrom (C : Circuit) (D : Nat → Nat) (t : Nat) : Rat :=
  C.given t fun s => if D (parities s.m C.detectors) = parities s.m C.observables then 0 else 1

private theorem outcomeFrom_zero (den : Nat) (ops : List Op) (s : PauliFrame) (t : Nat) :
    outcomeFrom den (fun _ => 0) ops s t = 0 := by
  have := outcomeFrom_linear den (fun _ => 0) 0 0 ops s t
  simp only [Rat.zero_mul, Rat.add_zero] at this
  exact this

/-- A probability is not negative. -/
theorem many_nonneg (hC : C.Proper) (t : Nat) : 0 ≤ C.many t := by
  have := outcomeFrom_mono (g := fun _ => 0) (h := fun _ => 1) (fun _ => by decide) hC .none t
  rwa [outcomeFrom_zero] at this

private theorem given_mul (hC : C.Proper) (t : Nat) {f : PauliFrame → Rat} (h₀ : ∀ s, 0 ≤ f s) (h₁ : ∀ s, f s ≤ 1) :
    C.many t * C.given t f = outcomeFrom C.den f C.ops .none t := by
  by_cases h : C.many t = 0
  · have low := outcomeFrom_mono (g := fun _ => 0) h₀ hC .none t
    have high := outcomeFrom_mono (h := fun _ => 1) h₁ hC .none t
    rw [outcomeFrom_zero] at low
    rw [show outcomeFrom C.den (fun _ => 1) C.ops .none t = 0 from h] at high
    rw [h, Rat.zero_mul]; exact Rat.le_antisymm low high
  · rw [Rat.mul_comm]; exact Rat.div_mul_cancel h

private theorem fail_unit (C : Circuit) (D : Nat → Nat) (s : PauliFrame) :
    (0 : Rat) ≤ (if D (parities s.m C.detectors) = parities s.m C.observables then 0 else 1) ∧
      (if D (parities s.m C.detectors) = parities s.m C.observables then 0 else 1) ≤ (1 : Rat) := by
  split <;> decide

/-- **Only runs with many faults count.**  If the decoder corrects all combinations of fewer than `t` faults, then the logical
error rate is the probability of `t` faults or more times the failure rate for such runs. -/
theorem ler_eq_many (hC : C.Proper) {t : Nat} (few : C.Corrects D (t - 1)) : C.ler D = C.many t * C.rateFrom D t := by
  rw [rateFrom, given_mul hC t (fun s => (fail_unit C D s).1) fun s => (fail_unit C D s).2]
  exact (outcomeFrom_eq fun k hk s run => if_pos (few k (by omega) s run)).symm

/-- A failure rate is at most one. -/
theorem rateFrom_le_one (hC : C.Proper) (D : Nat → Nat) (t : Nat) : C.rateFrom D t ≤ 1 := by
  by_cases h : C.many t = 0
  · rw [rateFrom, given, h, Rat.div_def, Rat.inv_zero, Rat.mul_zero]; decide
  · have pos : 0 < C.many t := by have := many_nonneg hC t; grind
    refine Rat.le_of_mul_le_mul_left ?_ pos
    rw [rateFrom, given_mul hC t (fun s => (fail_unit C D s).1) fun s => (fail_unit C D s).2, Rat.mul_one]
    exact outcomeFrom_mono (fun s => (fail_unit C D s).2) hC .none t

/-! ## Shots with many faults -/

private theorem given_linear {t : Nat} (h : C.many t ≠ 0) (x y : Rat) (g : PauliFrame → Rat) :
    C.given t (fun s => x * g s + y) = x * C.given t g + y := by
  have := Rat.mul_inv_cancel _ h
  rw [given, given, outcomeFrom_linear, show outcomeFrom C.den (fun _ => 1) C.ops .none t = C.many t from rfl]
  simp only [Rat.div_def]; grind

/-- A value that depends on success or failure only. -/
private theorem given_mix {t : Nat} (h : C.many t ≠ 0) (D : Nat → Nat) (x y : Rat) :
    C.given t (fun s => if C.fails D s then x else y) = C.rateFrom D t * x + (1 - C.rateFrom D t) * y := by
  have split : (fun s => if C.fails D s then x else y) =
      fun s => (x - y) * (if D (parities s.m C.detectors) = parities s.m C.observables then 0 else 1) + y := by
    funext s
    by_cases h : D (parities s.m C.detectors) = parities s.m C.observables <;> simp [fails, h] <;> grind
  rw [split, given_linear h, ← rateFrom]; grind

private theorem given_mono (hC : C.Proper) {t : Nat} (g h : PauliFrame → Rat) (le : ∀ s, g s ≤ h s) :
    C.given t g ≤ C.given t h := by
  rw [given, given, Rat.div_def, Rat.div_def]
  refine Rat.mul_le_mul_of_nonneg_right (outcomeFrom_mono le hC _ _) ?_
  by_cases k : C.many t = 0
  · rw [k, Rat.inv_zero]; exact Rat.le_refl
  · exact Rat.le_of_lt (Rat.inv_pos.2 (by have := many_nonneg hC t; grind))

/-- **What `atMost` means for runs with many faults.**  If the circuit runs `n` times, independently and under the condition
that `t` faults or more occur, then the decoder `D` fails at most `k` times with the probability `atMost (C.rateFrom D t) n k`. -/
theorem shots_atMost_given {t : Nat} (h : C.many t ≠ 0) (D : Nat → Nat) (n k : Nat) :
    LerProof.shots (C.given t) n (fun runs => if runs.countP (C.fails D) ≤ k then 1 else 0) = atMost (C.rateFrom D t) n k :=
  LerProof.shots_atMost (given_mix h D) n k

/-- **Confidence.**  Let `limit k` be the limit for the failure rate that is found after `k` failures, for example as in
`Circuit.stratified` with the same `δ` for all `k`.  Then the logical error rate is above `C.many t * limit k` with a
probability of at most `δ`. -/
theorem confidence_given (hC : C.Proper) {t : Nat} (h : C.many t ≠ 0) (few : C.Corrects D (t - 1)) {n : Nat}
    {limit : Nat → Rat} {δ : Rat} (h₀ : 0 ≤ δ)
    (right : ∀ k, limit k < C.rateFrom D t → atMost (C.rateFrom D t) n k ≤ δ) :
    LerProof.shots (C.given t) n
      (fun runs => if C.many t * limit (runs.countP (C.fails D)) < C.ler D then 1 else 0) ≤ δ := by
  have pos : 0 < C.many t := by have := many_nonneg hC t; grind
  simp only [ler_eq_many hC few, Rat.mul_lt_mul_left pos]
  exact shots_confidence (given_mix h D) (given_mono hC) h₀ right

/-! ## Other noise -/

/-- A fault that is impossible in the second list is impossible in the first one, whatever `r` is. -/
private theorem possible_of_below {r : Rat} {den' den : Nat} (h' : 0 < den') {l' l : List Fault}
    (h : Fault.Below r den' den l' l) {a' : Fault} (mem : a' ∈ l') (possible : 0 < a'.p) :
    ∃ a ∈ l, 0 < a.p ∧ ∀ s : PauliFrame, s.hit a' = s.hit a := by
  induction l' generalizing l with
  | nil => cases mem
  | cons b' l' ih =>
    cases l with
    | nil => cases h
    | cons b l =>
      obtain ⟨⟨hx, hz, hm, hp⟩, h⟩ := h
      rcases List.mem_cons.1 mem with rfl | mem
      · refine ⟨b, List.mem_cons_self, Nat.pos_of_ne_zero fun zero => ?_, fun s => by simp only [PauliFrame.hit, hx, hz, hm]⟩
        have pos := Rat.mul_pos (Rat.natCast_pos.2 possible) (Rat.inv_pos.2 (Rat.natCast_pos.2 h'))
        rw [zero, show ((0 : Nat) : Rat) = 0 from rfl, Rat.div_def, Rat.div_def, Rat.zero_mul, Rat.mul_zero] at hp
        exact Rat.not_lt.2 hp pos
      · obtain ⟨a, mem, h⟩ := ih h mem
        exact ⟨a, List.mem_cons_of_mem _ mem, h⟩

/-- The runs with other noise are runs with the noise of the second circuit, too. -/
private theorem runs_of_below {r : Rat} {den' den : Nat} (h' : 0 < den') {ops' ops : List Op}
    (h : Op.Below r den' den ops' ops) {s s' : PauliFrame} {k : Nat} (run : Runs ops' s k s') : Runs ops s k s' := by
  induction run generalizing ops with
  | done s =>
    cases ops with
    | nil => exact .done s
    | cons => cases h
  | @step op' ops' s s' k _ ih =>
    cases ops with
    | nil => cases op' <;> cases h
    | cons op ops =>
      cases op' <;> cases op <;> first
        | exact .step (op := .noise _) (ih h.2)
        | (obtain ⟨same, h⟩ := h; rw [← same]; exact .step (ih h))
  | @fault l' ops' s s' k a' mem possible _ ih =>
    cases ops with
    | nil => cases h
    | cons op ops =>
      cases op with
      | noise l =>
        obtain ⟨a, mem, possible, same⟩ := possible_of_below h' h.1 mem possible
        exact .fault mem possible (same _ ▸ ih h.2)
      | _ => cases h.1

/-- Correcting many faults includes correcting few. -/
theorem Corrects.mono {k j : Nat} (few : C.Corrects D k) (h : j ≤ k) : C.Corrects D j :=
  fun i hi => few i (Nat.le_trans hi h)

/-- **Which faults a decoder corrects does not depend on how likely they are.**  Here `C'` has the same operations as `C`,
and no fault is more than `r` times as likely.  The number `r` can be larger than one. -/
theorem Below.corrects {C' : Circuit} {r : Rat} (h : C'.Below r C) {k : Nat} (few : C.Corrects D k) : C'.Corrects D k :=
  fun j hj s run => by rw [h.detectors, h.observables]; exact few j hj s (runs_of_below h.den h.ops run)

end Circuit

/-! ## The probability of many faults, computed by the kernel

One number has a lane for each number `j < t` of faults.  Lane `j` is a limit for the probability that `t` faults or more
occur if there have been `j` already, in units of `1 / one`.  At first all lanes are zero, and for `t` faults the limit is
one.  A noisy operation, at which a fault occurs with the probability `p`, replaces the limits `v` by
`(1 - p) * v j + p * v (j + 1)`, because it takes `j` faults to `j` or `j + 1` faults.  After all operations, lane 0 is the
limit for a start without faults.  Everything is rounded up. -/

namespace Strata

/-- One more noisy operation, at which a fault occurs with a probability between `b / one` and `(b + 1) / one`.  Here `above`
is the limit one above the last lane, `carry` rounds up, and `mask` removes what the shift brings in from the next lane. -/
def step (one r w above carry mask b V : Nat) : Nat :=
  Nat.land (Nat.shiftRight (Nat.add (Nat.mul (Nat.sub one b) V)
    (Nat.add (Nat.mul (Nat.succ b) (Nat.add (Nat.shiftRight V w) above)) carry)) r) mask

/-- Numerator of the probability that one of the faults occurs. -/
noncomputable def total (l : List Fault) : Nat := List.rec 0 (fun a _ sum => Nat.add a.p sum) l

/-- A noisy operation whose faults have the probability `p / den` together, which must be at most one.  Then `next` goes on
with the number `n` of noisy operations so far and with the limits `V`. -/
noncomputable def noisy (den one r w above carry mask : Nat) (next : Nat → Nat → Bool) (n V p : Nat) : Bool :=
  Bool.rec false
    (force (Nat.succ n) fun n => force (step one r w above carry mask (Nat.div (Nat.mul p one) den) V) fun V => next n V)
    (Nat.ble p den)

/-- One operation. -/
noncomputable def pass (den one r w above carry mask : Nat) (next : Nat → Nat → Bool) (op : Op) : Nat → Nat → Bool :=
  Op.rec (fun _ => next) (fun _ => next) (fun _ _ => next) (fun _ _ => next) (fun _ => next) (fun _ _ => next)
    (fun l n V => force (total l) (noisy den one r w above carry mask next n V)) op

/-- All operations, one after the other, and then `last`. -/
noncomputable def loop (den one r w above carry mask : Nat) (last : Nat → Nat → Bool) (ops : List Op) : Nat → Nat → Bool :=
  List.rec last (fun op _ next => pass den one r w above carry mask next op) ops

/-- The first one of two operations in the short form, which is faster for common noise. -/
noncomputable def passFirst (den one r w above carry mask : Nat) (next : Nat → Nat → Bool) (t : Twin) : Nat → Nat → Bool :=
  Twin.rec (pass den one r w above carry mask next)
    (fun p _ _ n V => noisy den one r w above carry mask next n V p)
    (fun p _ _ n V => noisy den one r w above carry mask next n V p)
    (fun p _ _ n V => noisy den one r w above carry mask next n V p)
    (fun p _ _ n V => force (Nat.mul 3 p) (noisy den one r w above carry mask next n V))
    (fun p _ _ _ n V => force (Nat.mul 15 p) (noisy den one r w above carry mask next n V))
    (fun l _ n V => force (total l) (noisy den one r w above carry mask next n V)) t

/-- `loop` for the first operations of a list in the short form. -/
noncomputable def loopFirst (den one r w above carry mask : Nat) (last : Nat → Nat → Bool) (L : List Twin) :
    Nat → Nat → Bool :=
  List.rec last (fun t _ next => passFirst den one r w above carry mask next t) L

/-- The next numbers are `n'` and `V'`. -/
def same (n' V' n V : Nat) : Bool := Nat.beq n n' && Nat.beq V V'

section
variable {den one r w above carry mask : Nat} {last : Nat → Nat → Bool}

private theorem loop_noise (l : List Fault) (ops : List Op) (n V : Nat) :
    loop den one r w above carry mask last (.noise l :: ops) n V = (Nat.ble (total l) den &&
      loop den one r w above carry mask last ops (n + 1) (step one r w above carry mask (total l * one / den) V)) := by
  show force (total l) (noisy den one r w above carry mask _ n V) = _
  rw [force_eq, noisy]
  cases Nat.ble (total l) den with
  | false => rfl
  | true =>
    show force (Nat.succ n) _ = _
    rw [force_eq]
    exact force_eq _ _

private theorem passFirst_eq (next : Nat → Nat → Bool) (t : Twin) :
    passFirst den one r w above carry mask next t = pass den one r w above carry mask next t.first := by
  funext n V
  have sum {p q : Nat} (h : p = q) : force p (noisy den one r w above carry mask next n V) =
      force q (noisy den one r w above carry mask next n V) := by rw [h]
  cases t with
  | gate op => rfl
  | noise l' l => rfl
  | flipX p' p q => exact (force_eq p' (noisy den one r w above carry mask next n V)).symm
  | flipZ p' p q => exact (force_eq p' (noisy den one r w above carry mask next n V)).symm
  | flipM p' p i => exact (force_eq p' (noisy den one r w above carry mask next n V)).symm
  | one p' p q => refine sum ?_; show 3 * p' = p' + (p' + (p' + 0)); omega
  | two p' p a b =>
    refine sum ?_
    show 15 * p' = p' + (p' + (p' + (p' + (p' + (p' + (p' + (p' + (p' + (p' + (p' + (p' + (p' + (p' + (p' + 0))))))))))))))
    omega

/-- The short form gives the same result. -/
private theorem loopFirst_eq (L : List Twin) :
    loopFirst den one r w above carry mask last L = loop den one r w above carry mask last (L.map Twin.first) := by
  induction L with
  | nil => rfl
  | cons t L ih =>
    show passFirst den one r w above carry mask (loopFirst den one r w above carry mask last L) t = _
    rw [passFirst_eq, ih]; rfl

/-- The check can be done in parts. -/
private theorem loop_append {ops more : List Op} {n V n' V' : Nat}
    (h : loop den one r w above carry mask (same n' V') ops n V = true)
    (rest : loop den one r w above carry mask last more n' V' = true) :
    loop den one r w above carry mask last (ops ++ more) n V = true := by
  induction ops generalizing n V with
  | nil =>
    have h : same n' V' n V = true := h
    simp only [same, Bool.and_eq_true, Nat.beq_eq] at h
    rwa [List.nil_append, h.1, h.2]
  | cons op ops ih =>
    cases op with
    | noise l =>
      rw [loop_noise, Bool.and_eq_true] at h
      rw [List.cons_append, loop_noise, h.1, ih h.2]; rfl
    | _ => exact ih h

/-- Number of noisy operations. -/
private def noises : List Op → Nat
  | [] => 0
  | .noise _ :: ops => noises ops + 1
  | _ :: ops => noises ops

/-- The limits after all operations. -/
private noncomputable def after (den one r w above carry mask : Nat) : List Op → Nat → Nat
  | [], V => V
  | .noise l :: ops, V => after den one r w above carry mask ops (step one r w above carry mask (total l * one / den) V)
  | _ :: ops, V => after den one r w above carry mask ops V

private theorem total_eq (l : List Fault) : total l = (l.map Fault.p).sum := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.map_cons, List.sum_cons, ← ih]; rfl

/-- What the loop says. -/
private theorem loop_sound {ops : List Op} {n V : Nat} (h : loop den one r w above carry mask last ops n V = true) :
    (∀ l, .noise l ∈ ops → (l.map Fault.p).sum ≤ den) ∧
      last (n + noises ops) (after den one r w above carry mask ops V) = true := by
  induction ops generalizing n V with
  | nil => exact ⟨fun _ h => (nomatch h), h⟩
  | cons op ops ih =>
    cases op with
    | noise l =>
      rw [loop_noise, Bool.and_eq_true, Nat.ble_eq, total_eq] at h
      obtain ⟨all, last⟩ := ih h.2
      refine ⟨fun k hk => ?_, by rw [noises, after, total_eq, Nat.add_comm (noises ops), ← Nat.add_assoc]; exact last⟩
      rcases List.mem_cons.1 hk with e | hk
      · cases e; exact h.1
      · exact all k hk
    | _ =>
      obtain ⟨all, last⟩ := ih h
      exact ⟨fun k hk => all k (by simpa using hk), last⟩
end

/-! ### The probability without rounding -/

/-- Expected value of `v K`, where `K` is the number of faults at the operations `ops`. -/
private def mean (den : Nat) : List Op → (Nat → Rat) → Rat
  | [], v => v 0
  | .noise l :: ops, v => mean den ops fun j => noneOf den l * v j + (1 - noneOf den l) * v (j + 1)
  | _ :: ops, v => mean den ops v

private theorem mean_linear (den : Nat) (ops : List Op) (x y : Rat) (v w : Nat → Rat) :
    mean den ops (fun j => x * v j + y * w j) = x * mean den ops v + y * mean den ops w := by
  induction ops generalizing v w with
  | nil => rfl
  | cons op ops ih =>
    cases op with
    | noise l => simp only [mean]; rw [← ih]; exact congrArg _ (funext fun j => by grind)
    | _ => exact ih v w

/-- The probability of `t` faults or more does not depend on what the faults do. -/
private theorem many_eq_mean (den : Nat) (ops : List Op) (s : PauliFrame) (t : Nat) :
    outcomeFrom den (fun _ => 1) ops s t = mean den ops fun j => if t ≤ j then 1 else 0 := by
  induction ops generalizing s t with
  | nil => cases t <;> rfl
  | cons op ops ih =>
    cases op with
    | noise l =>
      have hit (c : Rat) : rsum l (fun a => (a.p : Rat) / den * c) = (1 - noneOf den l) * c := by
        rw [noneOf]
        induction l with
        | nil => simp only [List.map_nil, List.sum_nil, Rat.div_def, rsum_nil]; grind
        | cons a l ih =>
          rw [rsum_cons, ih, List.map_cons, List.sum_cons, Rat.natCast_add, Rat.div_def (_ + _), Rat.add_mul]
          simp only [Rat.div_def]; grind
      have next : (fun j => if t - 1 ≤ j then (1 : Rat) else 0) = fun j => if t ≤ j + 1 then 1 else 0 :=
        funext fun j => by by_cases h : t ≤ j + 1 <;> simp [h] <;> omega
      simp only [outcomeFrom, mean, ih, hit, mean_linear, next]
    | _ => exact ih _ _

/-! ### One step -/

/-- What one noisy operation does to an expected value. -/
private theorem step_le {den p one x y : Nat} (h0 : 0 < den) (hp : p ≤ den) (h1 : 0 < one) {a c : Rat}
    (ha : a * one ≤ x) (hc : c * one ≤ y) : ((1 - (p : Rat) / den) * a + (p : Rat) / den * c) * one ≤
      (((one - p * one / den) * x + ((p * one / den + 1) * y + (one - 1))) / one : Nat) := by
  obtain ⟨q₀, q₁⟩ := ratio_unit h0 hp
  have den₀ : (0 : Rat) < den := Rat.natCast_pos.2 h0
  have one₀ : (0 : Rat) < one := Rat.natCast_pos.2 h1
  have hq : (p : Rat) / den * den = p := Rat.div_mul_cancel (Rat.ne_of_gt den₀)
  have floor := Nat.div_mul_le_self (p * one) den
  have ceil := Nat.lt_mul_div_succ (p * one) h0
  have le : p * one / den ≤ one := Nat.div_le_of_le_mul (Nat.mul_le_mul_right one hp)
  generalize p * one / den = b at *
  generalize (p : Rat) / den = q at *
  have up := Nat.lt_mul_div_succ ((one - b) * x + ((b + 1) * y + (one - 1))) h1
  generalize ((one - b) * x + ((b + 1) * y + (one - 1))) / one = z at *
  have up : (one - b) * x + (b + 1) * y ≤ one * z := by rw [Nat.mul_add] at up; omega
  obtain ⟨rest, hrest⟩ := Nat.exists_eq_add_of_le le
  rw [show one - b = rest by omega] at up
  -- the same with fractions
  have hrest : (one : Rat) = b + rest := by exact_mod_cast hrest
  have up : (rest : Rat) * x + (b + 1) * y ≤ one * z := by exact_mod_cast up
  have share : q * one * den = p * one := by rw [← hq]; grind
  have floor : (b : Rat) ≤ q * one := by
    refine Rat.le_of_mul_le_mul_right (c := den) ?_ den₀
    rw [share]; exact_mod_cast floor
  have ceil : q * one ≤ b + 1 := by
    refine Rat.le_of_mul_le_mul_right (c := den) ?_ den₀
    rw [share, Rat.mul_comm (_ + 1)]; exact_mod_cast Nat.le_of_lt ceil
  have h₁ := Rat.mul_le_mul_of_nonneg_left ha (show 0 ≤ (1 - q) * one from Rat.mul_nonneg (by grind) (Rat.le_of_lt one₀))
  have h₂ := Rat.mul_le_mul_of_nonneg_left hc (show 0 ≤ q * one from Rat.mul_nonneg q₀ (Rat.le_of_lt one₀))
  have h₃ := Rat.mul_le_mul_of_nonneg_right (show (1 - q) * one ≤ rest by grind) (Rat.natCast_nonneg (a := x))
  have h₄ := Rat.mul_le_mul_of_nonneg_right ceil (Rat.natCast_nonneg (a := y))
  refine Rat.le_of_mul_le_mul_left (c := one) ?_ one₀
  grind

/-- Rounding makes a lane grow by two units or less. -/
private theorem step_small {b one x y B : Nat} (hb : b ≤ one) (hx : x ≤ B) (hy : y ≤ B) (hB : B < 2 * one) :
    ((one - b) * x + ((b + 1) * y + (one - 1))) / one ≤ B + 2 := by
  have h₁ := Nat.mul_le_mul_left (one - b) hx
  have h₂ := Nat.mul_le_mul_left (b + 1) hy
  have h₃ : (one - b) * B + (b + 1) * B = one * B + B := by
    rw [← Nat.add_mul, show one - b + (b + 1) = one + 1 by omega]; grind
  refine Nat.le_of_lt_succ ((Nat.div_lt_iff_lt_mul (by omega)).2 ?_)
  rw [show (B + 2).succ * one = one * B + 3 * one by grind]
  omega

section
variable {r w N above carry mask : Nat} (hw : 2 * r + 2 < w) (hN : 0 < N) (hA : above = 2 ^ r <<< (w * (N - 1)))
  (hC : carry = fill w (2 ^ r - 1) N) (hM : mask = fill w (2 ^ (w - r) - 1) N)
include hw hN hA hC hM

/-- The lanes after a step.  The bound `B` for the lanes before it makes sure that there is enough room. -/
private theorem lane_step {b V B : Nat} (hb : b ≤ 2 ^ r) (zero : ∀ j ≥ N, lane w V j = 0) (hB : 2 ^ r ≤ B)
    (room : B < 2 * 2 ^ r) (small : ∀ j, lane w V j ≤ B) (j : Nat) :
    lane w (step (2 ^ r) r w above carry mask b V) j = if j < N then
      ((2 ^ r - b) * lane w V j + ((b + 1) * (if j + 1 < N then lane w V (j + 1) else 2 ^ r) + (2 ^ r - 1))) / 2 ^ r
      else 0 := by
  have one := Nat.two_pow_pos r
  have fit : (2 ^ r - b) * B + ((b + 1) * B + (2 ^ r - 1)) < 2 ^ w := by
    have h₁ : (2 ^ r - b) * B + (b + 1) * B = (2 ^ r + 1) * B := by rw [← Nat.add_mul]; congr 1; omega
    have h₂ : (2 ^ r + 1) * B ≤ (2 ^ r + 1) * (2 * 2 ^ r) := Nat.mul_le_mul_left _ (Nat.le_of_lt room)
    have h₃ : 2 ^ (2 * r + 3) ≤ 2 ^ w := Nat.pow_le_pow_right (by decide) hw
    have h₄ : 2 ^ (2 * r + 3) = 8 * (2 ^ r * 2 ^ r) := by rw [Nat.pow_add, Nat.two_mul, Nat.pow_add]; omega
    have h₅ : 2 ^ r ≤ 2 ^ r * 2 ^ r := Nat.le_mul_of_pos_left _ one
    have h₆ : (2 ^ r + 1) * (2 * 2 ^ r) = 2 * (2 ^ r * 2 ^ r) + 2 * 2 ^ r := by grind
    omega
  have wide : 2 ^ r * 2 < 2 ^ w := Nat.pow_succ (m := r) (n := 2) ▸ Nat.pow_lt_pow_right (by decide) (by omega)
  -- the limits for one fault more
  have up (j : Nat) : lane w (V >>> w + above) j =
      if j + 1 < N then lane w V (j + 1) else if j + 1 = N then 2 ^ r else 0 := by
    have parts (j : Nat) : lane w (V >>> w) j + lane w above j =
        if j + 1 < N then lane w V (j + 1) else if j + 1 = N then 2 ^ r else 0 := by
      have := lane_shiftRight w V 1 j
      rw [Nat.mul_one] at this
      rw [this, hA, lane_single (show 2 ^ r < 2 ^ w by omega)]
      by_cases h : j + 1 < N
      · rw [if_pos h, if_neg (by omega), Nat.add_zero]
      · rw [if_neg h, zero (j + 1) (by omega), Nat.zero_add]
        by_cases e : j + 1 = N
        · rw [if_pos (by omega), if_pos e]
        · rw [if_neg (by omega), if_neg e]
    rw [lane_add fun j => ?_, parts]
    rw [parts]; have := small (j + 1); split
    · omega
    · split <;> omega
  have up_le (j : Nat) : lane w (V >>> w + above) j ≤ B := by
    rw [up]; have := small (j + 1); split
    · exact this
    · split <;> omega
  generalize hU : V >>> w + above = U at up up_le
  -- the sum
  have l₁ := lane_mul (k := w) (c := 2 ^ r - b) (x := V) fun j => by
    have := Nat.mul_le_mul_left (2 ^ r - b) (small j); omega
  have l₂ := lane_mul (k := w) (c := b + 1) (x := U) fun j => by
    have := Nat.mul_le_mul_left (b + 1) (up_le j); omega
  have l₃ := lane_fill (k := w) (c := 2 ^ r - 1) (by omega) N
  rw [← hC] at l₃
  have carry_le (j : Nat) : lane w carry j ≤ 2 ^ r - 1 := by rw [l₃]; split <;> omega
  have l₄ := lane_add (k := w) (x := (b + 1) * U) (y := carry) fun j => by
    rw [l₂]; have := Nat.mul_le_mul_left (b + 1) (up_le j); have := carry_le j; omega
  have l₅ := lane_add (k := w) (x := (2 ^ r - b) * V) (y := (b + 1) * U + carry) fun j => by
    rw [l₁, l₄, l₂]
    have := Nat.mul_le_mul_left (2 ^ r - b) (small j)
    have := Nat.mul_le_mul_left (b + 1) (up_le j)
    have := carry_le j
    omega
  show lane w (((2 ^ r - b) * V + ((b + 1) * (V >>> w + above) + carry)) >>> r &&& mask) j = _
  rw [hU, hM, Exact.lane_shift_mask (by omega)]
  by_cases h : j < N
  · rw [if_pos h, if_pos h, l₅, l₁, l₄, l₂, l₃, if_pos h, up]
    by_cases e : j + 1 < N
    · rw [if_pos e, if_pos e]
    · rw [if_neg e, if_neg e, if_pos (by omega)]
  · rw [if_neg h, if_neg h]

/-! ### All steps -/

include hw hN hA hC hM in
/-- Lane 0 becomes an upper bound for the expected value. -/
private theorem after_sound {den : Nat} (h0 : 0 < den) {ops : List Op}
    (hp : ∀ l, .noise l ∈ ops → (l.map Fault.p).sum ≤ den) {V : Nat} {v : Nat → Rat}
    (low : ∀ j < N, v j * (2 ^ r : Nat) ≤ lane w V j) (high : ∀ j ≥ N, v j ≤ 1) (zero : ∀ j ≥ N, lane w V j = 0)
    (small : ∀ j, lane w V j + 2 * noises ops < 2 * 2 ^ r) (few : 2 * noises ops < 2 ^ r) :
    mean den ops v * (2 ^ r : Nat) ≤ (lane w (after den (2 ^ r) r w above carry mask ops V) 0 : Nat) := by
  induction ops generalizing V v with
  | nil =>
    exact low 0 hN
  | cons op ops ih =>
    have later {l : List Fault} (h : .noise l ∈ ops) := hp l (List.mem_cons_of_mem _ h)
    cases op with
    | noise l =>
      have one := Nat.two_pow_pos r
      have hm := hp l List.mem_cons_self
      have hb : (l.map Fault.p).sum * 2 ^ r / den ≤ 2 ^ r := Nat.div_le_of_le_mul (Nat.mul_le_mul_right _ hm)
      rw [noises] at small few
      have lanes := lane_step hw hN hA hC hM hb zero (B := 2 * 2 ^ r - 2 * (noises ops + 1) - 1) (by omega) (by omega)
        fun j => by have := small j; omega
      rw [after, total_eq, mean]
      generalize step (2 ^ r) r w above carry mask ((l.map Fault.p).sum * 2 ^ r / den) V = V' at lanes
      have hq : noneOf den l = 1 - ((l.map Fault.p).sum : Nat) / (den : Rat) := rfl
      obtain ⟨q₀, q₁⟩ := ratio_unit h0 hm
      have hq' : 1 - noneOf den l = ((l.map Fault.p).sum : Nat) / (den : Rat) := by rw [hq]; grind
      rw [hq', hq]
      refine ih (fun _ => later) (fun j hj => ?_) (fun j hj => ?_) (fun j hj => ?_) (fun j => ?_) (by omega)
      · rw [lanes, if_pos hj]
        refine step_le h0 hm one (low j hj) ?_
        split
        · rename_i h; exact low _ h
        · have := Rat.mul_le_mul_of_nonneg_right (high (j + 1) (by omega)) (Rat.natCast_nonneg (a := 2 ^ r))
          rwa [Rat.one_mul] at this
      · have h₁ := Rat.mul_le_mul_of_nonneg_left (high j hj)
          (show 0 ≤ 1 - ((l.map Fault.p).sum : Nat) / (den : Rat) by grind)
        have h₂ := Rat.mul_le_mul_of_nonneg_left (high (j + 1) (by omega)) q₀
        grind
      · rw [lanes, if_neg (by omega)]
      · rw [lanes]
        split
        · have := step_small (x := lane w V j) (y := if j + 1 < N then lane w V (j + 1) else 2 ^ r)
            (B := 2 * 2 ^ r - 2 * (noises ops + 1) - 1) hb (by have := small j; omega)
            (by have := small (j + 1); split <;> omega) (by omega)
          omega
        · omega
    | _ => exact ih (fun _ => later) low high zero small few
end

/-! ### The check -/

/-- What is checked at the end: the probability is at most `x / y`, and the number `n` of noisy operations is not too large
for the rounding. -/
def final (x y n V : Nat) : Bool :=
  Nat.blt n (Nat.pow 2 100) && Nat.ble (Nat.mul (Nat.mod V (Nat.pow 2 248)) y) (Nat.mul x (Nat.pow 2 120))

/-- The constants of `step` for `N` lanes with 248 bits, where `2 ^ 120` stands for one. -/
noncomputable def withLanes (N : Nat) (f : Nat → Nat → Nat → Nat → Bool) : Bool :=
  force (Nat.pow 2 120) fun one =>
  force (Nat.shiftLeft one (Nat.mul 248 (Nat.pred N))) fun above =>
  force (fill 248 (Nat.pred one) N) fun carry =>
  force (fill 248 (Nat.pred (Nat.pow 2 128)) N) fun mask => f one above carry mask

/-- `loop` with `N` lanes. -/
noncomputable def along (den N : Nat) (last : Nat → Nat → Bool) (ops : List Op) (n V : Nat) : Bool :=
  withLanes N fun one above carry mask => loop den one 120 248 above carry mask last ops n V

/-- `loopFirst` with `N` lanes. -/
noncomputable def alongFirst (den N : Nat) (last : Nat → Nat → Bool) (L : List Twin) (n V : Nat) : Bool :=
  withLanes N fun one above carry mask => loopFirst den one 120 248 above carry mask last L n V

/-- The probability of `t` faults or more in the circuit `C` is at most `x / y`, where `t` is not zero.  The numbers in the
circuit are probabilities. -/
noncomputable def manyOk (C : Circuit) (t x y : Nat) : Bool :=
  Nat.blt 0 t && Nat.blt 0 y && Nat.blt 0 C.den && along C.den t (final x y) C.ops 0 0

/-- The limit can be computed in parts.  The first part has the short form `L`.  It ends with the numbers `n'` and `V'`,
where the second part begins. -/
theorem along_append {den N : Nat} {last : Nat → Nat → Bool} {L : List Twin} {ops more : List Op} {n V n' V' : Nat}
    (first : L.map Twin.first = ops) (h : alongFirst den N (same n' V') L n V = true)
    (rest : along den N last more n' V' = true) : along den N last (ops ++ more) n V = true := by
  subst first
  simp only [alongFirst, along, withLanes, force_eq, loopFirst_eq] at h rest ⊢
  exact loop_append h rest

/-- The parts together. -/
theorem manyOk_of_along {C : Circuit} {t x y : Nat} (first : (Nat.blt 0 t && Nat.blt 0 y && Nat.blt 0 C.den) = true)
    (h : along C.den t (final x y) C.ops 0 0 = true) : manyOk C t x y = true := by
  rw [manyOk, first, h]; rfl

/-- **What `manyOk` says.** -/
theorem manyOk_sound {C : Circuit} {t x y : Nat} (h : manyOk C t x y = true) :
    C.Proper ∧ 0 < y ∧ C.many t ≤ (x : Rat) / y := by
  simp only [manyOk, along, withLanes, force_eq, Bool.and_eq_true, Nat.blt_eq] at h
  obtain ⟨⟨⟨hN, hy⟩, den₀⟩, h⟩ := h
  obtain ⟨small, h⟩ := loop_sound h
  simp only [final, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq, Nat.zero_add] at h
  obtain ⟨few, sum⟩ := h
  have few : noises C.ops < 2 ^ 100 := few
  refine ⟨⟨den₀, small⟩, hy, ?_⟩
  have zero (j : Nat) : lane 248 0 j = 0 := by simp [lane]
  have total := after_sound (r := 120) (w := 248) (N := t) (v := fun j => if t ≤ j then 1 else 0) (V := 0) (by decide) hN rfl
    rfl rfl den₀ small (fun j hj => by rw [if_neg (by omega), Rat.zero_mul]; exact Rat.natCast_nonneg)
    (fun j _ => by split <;> decide) (fun j _ => zero j) (fun j => by rw [zero]; omega) (by omega)
  rw [← many_eq_mean C.den C.ops .none t, lane_zero] at total
  have y₀ : (0 : Rat) < y := Rat.natCast_pos.2 hy
  have one₀ : (0 : Rat) < (2 ^ 120 : Nat) := Rat.natCast_pos.2 (by decide)
  have total := Rat.mul_le_mul_of_nonneg_right total (Rat.le_of_lt y₀)
  rw [← Rat.natCast_mul] at total
  have total : C.many t * (2 ^ 120 : Nat) * y ≤ (x * 2 ^ 120 : Nat) := Rat.le_trans total (Rat.natCast_le_natCast.2 sum)
  rw [Rat.natCast_mul] at total
  refine Rat.le_of_mul_le_mul_right (Rat.le_of_mul_le_mul_right ?_ one₀) y₀
  rw [Rat.div_mul_cancel (Rat.ne_of_gt y₀)]
  grind

/-- `x / y * (u₁ / u₂) ≤ a / b`. -/
def productOk (x y u₁ u₂ a b : Nat) : Bool := Nat.blt 0 b && Nat.ble (Nat.mul (Nat.mul x u₁) b) (Nat.mul a (Nat.mul y u₂))

end Strata

/-- **Few faults by proof, many faults by samples.**  Assume that the decoder corrects all combinations of fewer than `t`
faults.  If its logical error rate were larger than `a / b`, then at most `k` failures in `n` independent runs with `t` faults
or more would have a probability of at most `d₁ / d₂`.  Here `x / y` is a limit for the probability of `t` faults or more, and
`u₁ / u₂` one for the failure rate of such runs. -/
theorem Circuit.stratified {C : Circuit} {t x y n k u₁ u₂ d₁ d₂ a b : Nat} (many : Strata.manyOk C t x y = true)
    (tail : tailOk n k u₁ u₂ d₁ d₂ = true) (product : Strata.productOk x y u₁ u₂ a b = true) {D : Nat → Nat}
    (few : C.Corrects D (t - 1)) (h : (a : Rat) / b < C.ler D) : atMost (C.rateFrom D t) n k ≤ (d₁ : Rat) / d₂ := by
  obtain ⟨hC, hy, many⟩ := Strata.manyOk_sound many
  refine atMost_of_tailOk tail (Rat.not_le.1 fun small => ?_) (C.rateFrom_le_one hC D t)
  have hu : 0 < u₂ := by
    simp only [tailOk, Bool.and_eq_true, Nat.blt_eq] at tail
    exact Nat.lt_of_le_of_lt (Nat.zero_le _) tail.1.1
  simp only [Strata.productOk, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq] at product
  obtain ⟨hb, product⟩ := product
  have y₀ : (0 : Rat) < y := Rat.natCast_pos.2 hy
  have u₀ : (0 : Rat) < u₂ := Rat.natCast_pos.2 hu
  have b₀ : (0 : Rat) < b := Rat.natCast_pos.2 hb
  -- both limits together
  have up : C.ler D ≤ (x : Rat) / y * ((u₁ : Rat) / u₂) := by
    rw [C.ler_eq_many hC few]
    exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_left small (C.many_nonneg hC t))
      (Rat.mul_le_mul_of_nonneg_right many (ratio_nonneg u₁ u₂))
  refine Rat.not_lt.2 (Rat.le_trans up ?_) h
  refine Rat.le_of_mul_le_mul_right ?_ (Rat.mul_pos b₀ (Rat.mul_pos y₀ u₀))
  have product : (x : Rat) * u₁ * b ≤ a * (y * u₂) := by exact_mod_cast product
  have hx : (x : Rat) / y * y = x := Rat.div_mul_cancel (Rat.ne_of_gt y₀)
  have hu : (u₁ : Rat) / u₂ * u₂ = u₁ := Rat.div_mul_cancel (Rat.ne_of_gt u₀)
  have ha : (a : Rat) / b * b = a := Rat.div_mul_cancel (Rat.ne_of_gt b₀)
  generalize (x : Rat) / y = p at *
  generalize (u₁ : Rat) / u₂ = u at *
  rw [show p * u * (b * (y * u₂)) = p * y * (u * u₂) * b by grind, hx, hu, ← Rat.mul_assoc, ha]
  exact product

end LerProof
