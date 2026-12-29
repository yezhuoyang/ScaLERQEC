import LogicalQ.FinalState
import LogicalQ.NoiseLoops
/-!
# Programs with decisions

A program can decide by its own results what it does next: `if e: c else: d`, and a loop with a limit is some of these, one inside of the other.  Here is
what such a program means beside noise, and two rules for it.

The first part has to be read.  The meaning is the run itself: the first part runs with its noise, then its results decide, and then the one or the other part
runs with its own noise, from the state that is there.  The rules are theorems about this.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerProb ScalerCore ScalerCore.Clifford
open scoped ENNReal

/-! ## What has to be read -/

private theorem steps_append {g g' : List (List Op)} {c c' : List Line} {s s' : List Step} (h : steps g c = some s) (h' : steps g' c' = some s') :
    steps (g ++ g') (c ++ c') = some (s ++ s') := by
  induction c generalizing g s with
  | nil =>
    cases g with
    | nil => obtain rfl : [] = s := by simpa [steps] using h
             exact h'
    | cons => simp [steps] at h
  | cons l c ih =>
    cases g with
    | nil => simp [steps] at h
    | cons g₀ g =>
      simp only [steps, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
      obtain ⟨x, hx, y, hy, rfl⟩ := h
      simp [steps, hx, ih hy]

/-- A part of a program without decisions: its lines with their noise, and what the lines do. -/
structure Straight where
  given : List (List Op) := []
  circuit : List Noisy := []
  does : List Step := []
  /-- what this part adds to the counter of the program -/
  adds : ℕ := 0
  is : steps given (clean circuit) = some does

/-- The same part, and its time step ends. -/
def Straight.tick (a : Straight) : Straight := ⟨a.given ++ [[]], a.circuit ++ [.line .tick], a.does ++ [⟨[], []⟩], a.adds, by
  rw [clean_append]; exact steps_append a.is rfl⟩

/-- First `a`, and in the next time step `c`. -/
def Straight.then (a c : Straight) : Straight := ⟨a.given ++ [] :: c.given, a.circuit ++ .line .tick :: c.circuit, a.does ++ ⟨[], []⟩ :: c.does, a.adds + c.adds, by
  rw [clean_append]; exact steps_append a.is (by simp [clean, steps, Line.step, c.is])⟩

/-- A program with decisions.  A decision is between two time steps. -/
inductive Deciding
  /-- no decision any more -/
  | ends (a : Straight)
  /-- `a`, and then `if e: yes else: no`, where `e` is about the results so far -/
  | decide (a : Straight) (e : (ℕ → Bool) → Bool) (yes no : Deciding)

/-- **The counter of the program** at the end of a run with the results `r`: all that the parts have added which have run. -/
def Deciding.counter : Deciding → (ℕ → Bool) → ℕ
  | .ends a, _ => a.adds
  | .decide a e yes no, r => a.adds + if e r then yes.counter r else no.counter r

/-- What the part does makes sense on `n` qubits, and it is the part without errors. -/
def Straight.Right (n : ℕ) (a : Straight) : Prop := ∀ op ∈ allOps a.does, op.isFault = false ∧ op.physical n

/-- `e` is about results that are there after `k` results. -/
def About (k : ℕ) (e : (ℕ → Bool) → Bool) : Prop := ∀ r r' : ℕ → Bool, (∀ m < k, r m = r' m) → e r = e r'

/-- All parts make sense on `n` qubits, and each decision is about results that are measured before it.  The program begins at the place `p`. -/
def Deciding.Right (n : ℕ) : Deciding → Pos → Prop
  | .ends a, _ => a.Right n
  | .decide a e yes no, p => a.Right n ∧ About (after (allOps a.does) p).recs e ∧ yes.Right n (after (allOps a.does) p) ∧ no.Right n (after (allOps a.does) p)

/-- First `a`, and in the next time step the program. -/
def Deciding.from (a : Straight) : Deciding → Deciding
  | .ends c => .ends (a.then c)
  | .decide c e yes no => .decide (a.then c) e yes no

/-- The errors of a part, as the model says: its places have their errors, each independent of all others. -/
noncomputable def Model.errors (M : Model) (V : Values) (resting : List ℕ) (circuit : List Noisy) : PMF Errors :=
  let S := placed resting (clean circuit)
  (M.noise V (Placed.sites S) []).map (Placed.all S)

/-- **Born's rule**: the mean of `f` over these courses of events.  Each has the square of its length as its probability, up to a common factor. -/
noncomputable def average (n : ℕ) (l : List Branch) (f : Branch → ℝ) : ℝ :=
  (l.map fun b => (norm n b.state : ℝ) * f b).sum / (l.map fun b => (norm n b.state : ℝ)).sum

/-- The part `a` runs with its noise, from the course of events `b` on.  `f` says what is worth how much after it, and this is its mean. -/
noncomputable def Model.after (M : Model) (V : Values) (resting : List ℕ) (n : ℕ) (a : Straight) (p : Pos) (b : Branch) (f : Branch → ℝ) : ℝ :=
  ∑' E, (M.errors V resting a.circuit E).toReal * average n (Clifford.branches 0 (withErrors n E 0 a.does) p b) f

/-- **A run**: `a` runs, then its results decide, and then the one part runs or the other. -/
noncomputable def Deciding.mean (M : Model) (V : Values) (resting : List ℕ) (n : ℕ) : Deciding → Pos → Branch → (Branch → ℝ) → ℝ
  | .ends a, p, b, f => M.after V resting n a p b f
  | .decide a e yes no, p, b, f => M.after V resting n a.tick p b fun b' =>
      if e b'.recs then yes.mean M V resting n (Clifford.after (allOps a.does) p) b' f else no.mean M V resting n (Clifford.after (allOps a.does) p) b' f

/-- The probability of the event `φ` in this state: `φ r v` is about the results `r` and the values `(−1)^v` of the operators `Ps`. -/
noncomputable def holdsIn (n : ℕ) (Ps : List Product) (φ : (ℕ → Bool) → List Bool → Prop) (b : Branch) : ℝ :=
  (part n Ps (φ b.recs) b.state : ℝ) / (4 ^ Ps.length * norm n b.state)

/-- The beginning: the first results are the values that are known, and `ψ` is the state. -/
def Start.branch (start : Start) (ψ : Clifford.State) : Branch := ⟨record (fun _ => false) 0 (start.map (·.2)), fun _ => false, ψ⟩

/-- **The mean of a number** `f` of the results at the end, if the program begins in the state `ψ`. -/
noncomputable def Deciding.expect (M : Model) (V : Values) (resting : List ℕ) (n : ℕ) (start : Start) (ψ : Clifford.State) (r : Deciding) (f : (ℕ → Bool) → ℕ) : ℝ :=
  r.mean M V resting n { recs := start.length } (start.branch ψ) fun b => f b.recs

/-- **The probability of an event** about the final state, if the program begins in the state `ψ`. -/
noncomputable def Deciding.chance (M : Model) (V : Values) (resting : List ℕ) (n : ℕ) (start : Start) (ψ : Clifford.State) (r : Deciding) (Ps : List Product)
    (φ : (ℕ → Bool) → List Bool → Prop) : ℝ :=
  r.mean M V resting n { recs := start.length } (start.branch ψ) (holdsIn n Ps φ)

/-- **A loop with a limit**: `a` runs, and as long as `again` holds, it runs again, at most `left` times more.  `again j` is the condition after the turn `j`, about all
results so far.  After the last turn the program ends, whatever `again` says. -/
def Deciding.turns (a : Straight) (again : ℕ → (ℕ → Bool) → Bool) : (j left : ℕ) → Deciding
  | _, 0 => .ends a
  | j, left + 1 => .decide a (again j) (turns a again (j + 1) left) (.ends { is := rfl })

/-- How many turns the loop has, from the turn `j` on: 1, and one more for each time that `again` holds. -/
def Deciding.turnsOf (again : ℕ → (ℕ → Bool) → Bool) : (j left : ℕ) → (ℕ → Bool) → ℕ
  | _, 0, _ => 1
  | j, left + 1, r => if again j r then turnsOf again (j + 1) left r + 1 else 1

/-- `again` holds after each of the turns `j, …, j + k`. -/
def Deciding.still (again : ℕ → (ℕ → Bool) → Bool) : (j k : ℕ) → (ℕ → Bool) → Bool
  | j, 0, r => again j r
  | j, k + 1, r => again j r && still again (j + 1) k r

/-- `k + 1` turns, one after the other, without a decision -/
def Straight.times (a : Straight) : ℕ → Straight
  | 0 => a
  | k + 1 => a.then (a.times k)

/-! ## Means over all errors -/

section Mean
variable {α β : Type*}

/-- The mean of `g`. -/
noncomputable def meanOver (P : PMF α) (g : α → ℝ) : ℝ := ∑' a, (P a).toReal * g a

theorem summable_real (P : PMF α) : Summable fun a => (P a).toReal := ENNReal.summable_toReal (by rw [P.tsum_coe]; exact ENNReal.one_ne_top)

theorem meanOver_summable (P : PMF α) {g : α → ℝ} {B : ℝ} (h : ∀ a, 0 ≤ g a ∧ g a ≤ B) : Summable fun a => (P a).toReal * g a :=
  ((summable_real P).mul_right B).of_nonneg_of_le (fun a => mul_nonneg ENNReal.toReal_nonneg (h a).1) fun a => mul_le_mul_of_nonneg_left (h a).2 ENNReal.toReal_nonneg

theorem meanOver_nonneg (P : PMF α) {g : α → ℝ} (h : ∀ a, 0 ≤ g a) : 0 ≤ meanOver P g := tsum_nonneg fun a => mul_nonneg ENNReal.toReal_nonneg (h a)

theorem meanOver_const (P : PMF α) (B : ℝ) : meanOver P (fun _ => B) = B := by
  rw [meanOver, tsum_mul_right, ← ENNReal.tsum_toReal_eq P.apply_ne_top, P.tsum_coe]; simp

theorem meanOver_le (P : PMF α) {g : α → ℝ} {B : ℝ} (h : ∀ a, 0 ≤ g a ∧ g a ≤ B) : meanOver P g ≤ B := by
  have hB : ∀ a, 0 ≤ (fun _ : α => B) a ∧ (fun _ : α => B) a ≤ B := fun a => ⟨(h a).1.trans (h a).2, le_rfl⟩
  calc meanOver P g ≤ meanOver P (fun _ => B) := (meanOver_summable P h).tsum_le_tsum (fun a => mul_le_mul_of_nonneg_left (h a).2 ENNReal.toReal_nonneg) (meanOver_summable P hB)
    _ = B := meanOver_const P B

theorem meanOver_congr (P : PMF α) {g g' : α → ℝ} (h : ∀ a, P a ≠ 0 → g a = g' a) : meanOver P g = meanOver P g' :=
  tsum_congr fun a => by
    by_cases h0 : P a = 0
    · simp [h0]
    · rw [h a h0]

theorem meanOver_ofReal (P : PMF α) {g : α → ℝ} {B : ℝ} (h : ∀ a, 0 ≤ g a ∧ g a ≤ B) : ENNReal.ofReal (meanOver P g) = ∑' a, P a * ENNReal.ofReal (g a) := by
  rw [meanOver, ENNReal.ofReal_tsum_of_nonneg (fun a => mul_nonneg ENNReal.toReal_nonneg (h a).1) (meanOver_summable P h)]
  exact tsum_congr fun a => by rw [ENNReal.ofReal_mul ENNReal.toReal_nonneg, ENNReal.ofReal_toReal (P.apply_ne_top a)]

/-- First `a`, then `y` by a law that depends on `a`. -/
theorem meanOver_bind (P : PMF α) (Q : α → PMF β) {g : β → ℝ} {B : ℝ} (h : ∀ y, 0 ≤ g y ∧ g y ≤ B) : meanOver (P.bind Q) g = meanOver P fun a => meanOver (Q a) g := by
  have h' : ∀ a, 0 ≤ meanOver (Q a) g ∧ meanOver (Q a) g ≤ B := fun a => ⟨meanOver_nonneg _ fun y => (h y).1, meanOver_le _ h⟩
  refine (ENNReal.ofReal_eq_ofReal_iff (meanOver_nonneg _ fun y => (h y).1) (meanOver_nonneg _ fun a => (h' a).1)).1 ?_
  rw [meanOver_ofReal _ h, meanOver_ofReal _ h']
  simp only [meanOver_ofReal _ h, PMF.bind_apply, ← ENNReal.tsum_mul_right, ← ENNReal.tsum_mul_left]
  rw [ENNReal.tsum_comm]
  simp only [mul_assoc]

theorem meanOver_pure (b : β) (g : β → ℝ) : meanOver (PMF.pure b) g = g b := by
  classical
  rw [meanOver, tsum_eq_single b fun y hy => by simp [PMF.pure_apply, hy]]
  simp

theorem meanOver_map (P : PMF α) (φ : α → β) {g : β → ℝ} {B : ℝ} (h : ∀ y, 0 ≤ g y ∧ g y ≤ B) : meanOver (P.map φ) g = meanOver P fun a => g (φ a) := by
  rw [← PMF.bind_pure_comp, meanOver_bind _ _ h]
  simp only [Function.comp_apply, meanOver_pure]

theorem meanOver_plus [AddCommMonoid α] (P Q : PMF α) {g : α → ℝ} {B : ℝ} (h : ∀ y, 0 ≤ g y ∧ g y ≤ B) : meanOver (plus P Q) g = meanOver P fun a => meanOver Q fun b => g (a + b) := by
  rw [plus, meanOver_bind _ _ h]
  simp only [meanOver_map _ _ h]

theorem meanOver_add (P : PMF α) {g g' : α → ℝ} {B B' : ℝ} (h : ∀ a, 0 ≤ g a ∧ g a ≤ B) (h' : ∀ a, 0 ≤ g' a ∧ g' a ≤ B') :
    meanOver P (fun a => g a + g' a) = meanOver P g + meanOver P g' := by
  simp only [meanOver, mul_add]
  exact (meanOver_summable P h).tsum_add (meanOver_summable P h')

end Mean

/-! ## Means over the courses of events -/

section Average
variable {n : ℕ}

theorem norm_real (n : ℕ) (ψ : Clifford.State) : (0 : ℝ) ≤ norm n ψ := by exact_mod_cast norm_nonneg n ψ

theorem lengths_nonneg (l : List Branch) : (0 : ℝ) ≤ (l.map fun b => (norm n b.state : ℝ)).sum :=
  List.sum_nonneg fun x hx => by obtain ⟨b, -, rfl⟩ := List.mem_map.1 hx; exact norm_real n _

theorem average_congr {l : List Branch} {f g : Branch → ℝ} (h : ∀ b ∈ l, norm n b.state ≠ 0 → f b = g b) : average n l f = average n l g := by
  unfold average
  congr 2
  exact List.map_congr_left fun b hb => by
    by_cases h0 : norm n b.state = 0
    · simp [h0]
    · rw [h b hb h0]

theorem average_nonneg (l : List Branch) {f : Branch → ℝ} (h : ∀ b, 0 ≤ f b) : 0 ≤ average n l f :=
  div_nonneg (List.sum_nonneg fun x hx => by obtain ⟨b, -, rfl⟩ := List.mem_map.1 hx; exact mul_nonneg (norm_real n _) (h b)) (lengths_nonneg l)

theorem average_le (l : List Branch) {f : Branch → ℝ} {B : ℝ} (hB : 0 ≤ B) (h : ∀ b, f b ≤ B) : average n l f ≤ B := by
  refine div_le_of_le_mul₀ (lengths_nonneg l) hB ?_
  rw [← List.sum_map_mul_left]
  exact List.sum_le_sum fun b _ => by rw [mul_comm B]; exact mul_le_mul_of_nonneg_left (h b) (norm_real n _)

theorem average_add (l : List Branch) (f g : Branch → ℝ) : average n l (fun b => f b + g b) = average n l f + average n l g := by
  simp only [average, mul_add, List.sum_map_add, add_div]

theorem average_over {α : Type*} (P : PMF α) (l : List Branch) {f : α → Branch → ℝ} {B : ℝ} (h : ∀ a b, 0 ≤ f a b ∧ f a b ≤ B) :
    average n l (fun b => meanOver P fun a => f a b) = meanOver P fun a => average n l (f a) := by
  have one : ∀ l : List Branch, (l.map fun b => (norm n b.state : ℝ) * meanOver P fun a => f a b).sum = meanOver P (fun a => (l.map fun b => (norm n b.state : ℝ) * f a b).sum) ∧
      Summable fun a => (P a).toReal * (l.map fun b => (norm n b.state : ℝ) * f a b).sum := fun l => by
    induction l with
    | nil => simp [meanOver]
    | cons b l ih =>
      have s1 : Summable fun a => (P a).toReal * ((norm n b.state : ℝ) * f a b) := by
        have := (meanOver_summable P fun a => h a b).mul_left (norm n b.state : ℝ)
        refine this.congr fun a => by ring
      constructor
      · simp only [List.map_cons, List.sum_cons]
        rw [ih.1]
        simp only [meanOver, mul_add]
        rw [s1.tsum_add ih.2, ← tsum_mul_left]
        congr 1
        exact tsum_congr fun a => by ring
      · simp only [List.map_cons, List.sum_cons, mul_add]
        exact s1.add ih.2
  simp only [average]
  rw [(one l).1, meanOver, ← tsum_div_const]
  exact tsum_congr fun a => by rw [mul_div_assoc]

theorem lengths_total {c : List Op} (hc : ∀ op ∈ c, op.physical n) (p : Pos) (b : Branch) :
    ((Clifford.branches 0 c p b).map fun b => (norm n b.state : ℝ)).sum = ((c.map Op.factor).foldr (· * ·) 1 : ℤ) * norm n b.state := by
  have := weight_total 0 hc p b
  rw [← Int.cast_mul, ← this, Clifford.weight, Int.cast_list_sum, List.map_map]
  simp [Function.comp_def]

/-- One part after the other. -/
theorem average_append {x y : List Op} (hx : ∀ op ∈ x, op.physical n) (hy : ∀ op ∈ y, op.physical n) (p : Pos) (b : Branch) (f : Branch → ℝ) :
    average n (Clifford.branches 0 (x ++ y) p b) f =
      average n (Clifford.branches 0 x p b) fun b' => average n (Clifford.branches 0 y (Clifford.after x p) b') f := by
  have hxy : ∀ op ∈ x ++ y, op.physical n := fun op h => (List.mem_append.1 h).elim (hx op) (hy op)
  have ne : (((y.map Op.factor).foldr (· * ·) 1 : ℤ) : ℝ) ≠ 0 := by exact_mod_cast factors_ne hy
  set F : ℝ := (((y.map Op.factor).foldr (· * ·) 1 : ℤ) : ℝ) with hF
  set q := Clifford.after x p
  -- the length of the parts from one course of events on
  have one : ∀ b' : Branch, (norm n b'.state : ℝ) * average n (Clifford.branches 0 y q b') f =
      ((Clifford.branches 0 y q b').map fun b => (norm n b.state : ℝ) * f b).sum / F := fun b' => by
    rw [average, lengths_total hy, ← hF]
    by_cases h0 : norm n b'.state = 0
    · have zero : ∀ b'' ∈ Clifford.branches 0 y q b', norm n b''.state = 0 := fun b'' hb => by
        by_contra h; exact norm_later 0 hy hb h h0
      rw [List.map_congr_left (g := fun _ => (0 : ℝ)) fun b'' hb => by simp [zero b'' hb]]
      simp [h0]
    · have : (norm n b'.state : ℝ) ≠ 0 := by exact_mod_cast h0
      field_simp
  have split : ∀ (l : List Branch) (g : Branch → ℝ), ((l.flatMap (Clifford.branches 0 y q)).map g).sum = (l.map fun b' => ((Clifford.branches 0 y q b').map g).sum).sum := fun l g => by
    induction l with
    | nil => rfl
    | cons b l ih => rw [List.flatMap_cons, List.map_append, List.sum_append, ih, List.map_cons, List.sum_cons]
  rw [average, average, branches_append, split, split]
  simp only [one, lengths_total hy, ← hF]
  simp only [div_eq_mul_inv, List.sum_map_mul_left, List.sum_map_mul_right, mul_inv]
  ring

end Average

/-! ## The errors of two parts -/

/-- The errors of a part that begins at the line `k`. -/
noncomputable def laterBy (k : ℕ) : Errors →+ Errors := (Function.ExtendByZero.linearMap (ZMod 2) (Bit.later k)).toAddMonoidHom

theorem Bit.later_injective (k : ℕ) : Function.Injective (Bit.later k) := fun a b h => by
  cases a <;> cases b <;> simp only [Bit.later, Gap.later, Bit.x.injEq, Bit.z.injEq, Bit.result.injEq, Bit.report.injEq, Gap.mk.injEq, reduceCtorEq] at h
  · rename_i g _ g' _; obtain ⟨⟨h1, h2⟩, h3⟩ := h; cases g; cases g'; simp at h1 h2 ⊢; exact ⟨⟨h1, h2⟩, h3⟩
  · rename_i g _ g' _; obtain ⟨⟨h1, h2⟩, h3⟩ := h; cases g; cases g'; simp at h1 h2 ⊢; exact ⟨⟨h1, h2⟩, h3⟩
  · obtain ⟨h1, h2⟩ := h; simp at h1 h2 ⊢; exact ⟨h1, h2⟩
  · rename_i g _ g' _; obtain ⟨⟨h1, h2⟩, h3⟩ := h; cases g; cases g'; simp at h1 h2 ⊢; exact ⟨⟨h1, h2⟩, h3⟩

theorem laterBy_later (k : ℕ) (E : Errors) (b : Bit) : laterBy k E (b.later k) = E b := (Bit.later_injective k).extend_apply E 0 b

/-- The line of a bit. -/
def Bit.line : Bit → ℕ
  | x gap _ | z gap _ | report gap _ => gap.line
  | result l _ => l

theorem laterBy_early (k : ℕ) (E : Errors) {b : Bit} (h : b.line < k) : laterBy k E b = 0 :=
  Function.extend_apply' _ _ _ fun ⟨a, e⟩ => by subst e; cases a <;> simp [Bit.later, Gap.later, Bit.line] at h

theorem laterBy_single (k : ℕ) (b : Bit) : laterBy k (Pi.single b 1) = Pi.single (b.later k) 1 := by
  funext c
  by_cases h : ∃ a : Bit, a.later k = c
  · obtain ⟨a, rfl⟩ := h
    rw [laterBy_later]
    simp only [Pi.single_apply, (Bit.later_injective k).eq_iff]
  · rw [show laterBy k (Pi.single b 1) c = 0 from Function.extend_apply' _ _ _ h, Pi.single_apply, if_neg fun e => h ⟨b, e.symm⟩]

theorem Placed.errors_later (k : ℕ) (s : Placed) (e : Event) : (s.later k).errors e = laterBy k (s.errors e) := by
  have letter : ∀ (p : Letter) (g : Gap) q, p.errors (g.later k) q = laterBy k (p.errors g q) := fun p g q => by
    cases p <;> simp only [Letter.errors, map_zero, map_add, laterBy_single, Bit.later]
  unfold Placed.errors
  rw [map_list_sum, List.map_map]
  congr 1
  refine List.map_congr_left fun a _ => ?_
  cases a with
  | error side p q => cases side <;> exact letter ..
  | wrong => exact (laterBy_single ..).symm
  | report side =>
    cases side
    · exact (laterBy_single k (.report s.before (s.site.qubits.headD 0))).symm
    all_goals exact (laterBy_single k (.report s.after (s.site.qubits.headD 0))).symm
  | _ => exact (map_zero _).symm

variable {M : Model} {V : Values} {resting : List ℕ}

theorem Model.errors_total (circuit : List Noisy) : M.errors V resting circuit =
    total ((placed resting (clean circuit)).flatMap fun s => (M.choices V s.site).map fun c => c.law.map s.errors) := Placed.all_law _ (M.choices V)

/-- **What comes later does not change the errors before it**: the errors of `a; c` are those of `a` and those of `c`, and they are independent. -/
theorem Model.errors_append (a c : List Noisy) : M.errors V resting (a ++ .line .tick :: c) =
    plus (M.errors V resting (a ++ [.line .tick])) ((M.errors V resting c).map (laterBy ((clean a).length + 1))) := by
  have e1 : clean (a ++ .line .tick :: c) = clean a ++ .tick :: clean c := clean_append ..
  have e2 : clean (a ++ [Noisy.line .tick]) = clean a ++ [.tick] := clean_append ..
  rw [errors_total, errors_total, errors_total, e1, e2, placed_append, List.flatMap_append, total_append, total_map,
    show placed resting (clean c) [] (0 + ((clean a).length + 1)) = _ from placed_later ((clean a).length + 1) resting (clean c) [] 0]
  congr 2
  rw [List.flatMap_map, List.map_flatMap]
  refine List.flatMap_congr fun s _ => ?_
  rw [List.map_map]
  refine List.map_congr_left fun x _ => ?_
  rw [Function.comp_apply, PMF.map_comp]
  congr 1
  funext e
  exact s.errors_later _ e

theorem Placed.act_early {k : ℕ} {s : Placed} (h : s.before.line < k ∧ s.after.line < k ∧ s.result.line < k) (a : Act) {b : Bit} (hb : k ≤ b.line) :
    s.act a b = 0 := by
  have single : ∀ c : Bit, c.line < k → (Pi.single c 1 : Errors) b = 0 := fun c hc => by
    rw [Pi.single_apply, if_neg fun e => by subst e; omega]
  have letter : ∀ (p : Letter) (g : Gap) q, g.line < k → p.errors g q b = 0 := fun p g q hg => by
    cases p <;> simp [Letter.errors, single (.x g q) hg, single (.z g q) hg]
  cases a with
  | error side p q => cases side <;> first | exact letter _ _ _ h.1 | exact letter _ _ _ h.2.1
  | wrong => exact single _ h.2.2
  | report side => cases side <;> first | exact single (.report s.before _) h.1 | exact single (.report s.after _) h.2.1
  | _ => rfl

/-- All places of a part that ends with a `TICK` are before the next line. -/
theorem placed_early (resting : List ℕ) (c step : List Line) (i : ℕ) :
    ∀ s ∈ placed resting (c ++ [.tick]) step i, s.before.line < i + (c.length + 1) ∧ s.after.line < i + (c.length + 1) ∧ s.result.line < i + (c.length + 1) := by
  have one : ∀ (l : Line) (i : ℕ), ∀ s ∈ l.placed i, s.before.line < i + 2 ∧ s.after.line < i + 2 ∧ s.result.line < i + 2 := fun l i s hs => by
    cases l with
    | op g groups ideal =>
      cases ideal
      · simp only [Line.placed, List.mem_flatMap, List.mem_map] at hs
        obtain ⟨x, -, h, -, rfl⟩ := hs
        refine ⟨by simp, ?_, by simp [Bit.line]⟩
        dsimp only
        split_ifs <;> simp
      · simp [Line.placed] at hs
    | mark name groups =>
      simp only [Line.placed, List.mem_map] at hs
      obtain ⟨x, -, rfl⟩ := hs
      simp [Bit.line]
    | _ => simp [Line.placed] at hs
  induction c generalizing step i with
  | nil =>
    intro s hs
    simp only [List.nil_append, placed, List.append_nil, List.mem_map] at hs
    obtain ⟨x, -, rfl⟩ := hs
    simp [Bit.line]
  | cons l c ih =>
    intro s hs
    have rest : ∀ step, s ∈ placed resting (c ++ [.tick]) step (i + 1) →
        s.before.line < i + ((l :: c).length + 1) ∧ s.after.line < i + ((l :: c).length + 1) ∧ s.result.line < i + ((l :: c).length + 1) := fun step h => by
      have := ih step (i + 1) s h
      simp only [List.length_cons]; omega
    have tick : ∀ x : Site, s = ⟨x, ⟨i, false⟩, ⟨i, false⟩, .result i 0⟩ → s.before.line < i + ((l :: c).length + 1) ∧ s.after.line < i + ((l :: c).length + 1) ∧ s.result.line < i + ((l :: c).length + 1) :=
      fun x e => by subst e; simp [Bit.line]
    cases l with
    | tick =>
      simp only [List.cons_append, placed, List.mem_append, List.mem_map] at hs
      rcases hs with ⟨x, -, e⟩ | hs
      · exact tick x e.symm
      · exact rest _ hs
    | _ =>
      simp only [List.cons_append, placed, List.mem_append] at hs
      rcases hs with hs | hs
      · have := one _ i s hs
        simp only [List.length_cons]; omega
      · exact rest _ hs

/-- Errors of a part that ends with a `TICK` are before the next line. -/
theorem Model.errors_early {c : List Noisy} {E : Errors} (h : M.errors V resting (c ++ [.line .tick]) E ≠ 0) {b : Bit} (hb : (clean c).length + 1 ≤ b.line) :
    E b = 0 := by
  obtain ⟨f, -, rfl⟩ := (PMF.mem_support_map_iff ..).1 ((PMF.mem_support_iff ..).2 h)
  rw [Placed.all, Finset.sum_apply]
  refine Finset.sum_eq_zero fun i _ => ?_
  rw [Placed.errors]
  have e : clean (c ++ [Noisy.line .tick]) = clean c ++ [.tick] := clean_append ..
  have mem : ∀ s ∈ placed resting (clean (c ++ [Noisy.line .tick])), s.before.line < (clean c).length + 1 ∧ s.after.line < (clean c).length + 1 ∧
      s.result.line < (clean c).length + 1 := by
    rw [e]; simpa only [Nat.zero_add] using placed_early resting (clean c) [] 0
  have mem := mem _ (List.getElem_mem (by simpa [Placed.sites] using i.2 : i.1 < _))
  generalize f i = ev
  induction ev with
  | nil => rfl
  | cons a ev ih => rw [List.map_cons, List.sum_cons, Pi.add_apply, Placed.act_early mem a hb, ih, add_zero]

/-! ## Circuits with the errors of two parts -/

theorem errorsAt_congr {E E' : Errors} {g g' : Gap} (h : ∀ q, E (.x g q) = E' (.x g' q) ∧ E (.z g q) = E' (.z g' q)) (n : ℕ) : errorsAt E g n = errorsAt E' g' n := by
  unfold errorsAt; simp only [(h _).1, (h _).2]

theorem misread_congr {E E' : Errors} {i i' : ℕ} (h : ∀ k, E (.result i k) = E' (.result i' k)) (k : ℕ) (c : List Op) : misread E i k c = misread E' i' k c := by
  induction c generalizing k with
  | nil => rfl
  | cons op c ih => cases op <;> simp only [misread, ih, h]

theorem withErrors_congr {n : ℕ} {E E' : Errors} {i j : ℕ} (h : ∀ b : Bit, i ≤ b.line → E (b.later j) = E' b) (c : List Step) :
    withErrors n E (i + j) c = withErrors n E' i c := by
  induction c generalizing i with
  | nil => exact errorsAt_congr (fun q => ⟨h (.x ⟨i, false⟩ q) le_rfl, h (.z ⟨i, false⟩ q) le_rfl⟩) n
  | cons s c ih =>
    have e : i + j + 1 = i + 1 + j := by omega
    simp only [withErrors, e]
    rw [ih (i := i + 1) fun b hb => h b (by omega), errorsAt_congr (g := ⟨i + j, false⟩) (g' := ⟨i, false⟩) (fun q => ⟨h (.x ⟨i, false⟩ q) le_rfl, h (.z ⟨i, false⟩ q) le_rfl⟩) n,
      errorsAt_congr (g := ⟨i + j, true⟩) (g' := ⟨i, true⟩) (fun q => ⟨h (.x ⟨i, true⟩ q) le_rfl, h (.z ⟨i, true⟩ q) le_rfl⟩) n,
      misread_congr (i := i + j) (i' := i) (fun k => h (.result i k) le_rfl)]

theorem errorsAt_none {E : Errors} {g : Gap} (h : ∀ q, E (.x g q) = 0 ∧ E (.z g q) = 0) (n : ℕ) : errorsAt E g n = [] := by
  simp [errorsAt, (h _).1, (h _).2]

/-- The circuit `a; c` with the errors of both is `a` with its errors, and then `c` with its errors. -/
theorem withErrors_append (n : ℕ) {E E' : Errors} (a c : List Step) (i : ℕ) (early : ∀ b : Bit, i + (a.length + 1) ≤ b.line → E b = 0) :
    withErrors n (E + laterBy (i + (a.length + 1)) E') i (a ++ ⟨[], []⟩ :: c) = withErrors n E i (a ++ [⟨[], []⟩]) ++ withErrors n E' 0 c := by
  have before : ∀ (j : ℕ) (b : Bit), b.line < i + (a.length + 1) → (E + laterBy (i + (a.length + 1)) E') b = E b := fun _ b hb => by
    rw [Pi.add_apply, laterBy_early _ _ hb, add_zero]
  have after : withErrors n (E + laterBy (i + (a.length + 1)) E') (i + (a.length + 1)) c = withErrors n E' 0 c := by
    have := withErrors_congr (n := n) (E := E + laterBy (i + (a.length + 1)) E') (E' := E') (i := 0) (j := i + (a.length + 1)) (fun b _ => by
      rw [Pi.add_apply, laterBy_later, early _ (by cases b <;> simp [Bit.later, Gap.later, Bit.line]), zero_add]) c
    rwa [Nat.zero_add] at this
  generalize hF : E + laterBy (i + (a.length + 1)) E' = F at before after
  clear hF
  induction a generalizing i with
  | nil =>
    simp only [List.length_nil, Nat.zero_add] at before after early
    simp only [List.nil_append, withErrors, misread, after]
    rw [errorsAt_congr (E := F) (E' := E) (g := ⟨i, false⟩) (g' := ⟨i, false⟩) (fun q => ⟨before i _ (by simp [Bit.line]), before i _ (by simp [Bit.line])⟩),
      errorsAt_congr (E := F) (E' := E) (g := ⟨i, true⟩) (g' := ⟨i, true⟩) (fun q => ⟨before i _ (by simp [Bit.line]), before i _ (by simp [Bit.line])⟩),
      errorsAt_none (g := ⟨i + 1, false⟩) (fun q => ⟨early _ (by simp [Bit.line]), early _ (by simp [Bit.line])⟩)]
    simp
  | cons s a ih =>
    have e : i + 1 + (a.length + 1) = i + ((s :: a).length + 1) := by simp only [List.length_cons]; omega
    have ih := ih (i + 1) (by rwa [e]) (by rwa [e]) (by rwa [e])
    simp only [List.cons_append, withErrors, ih, List.append_assoc]
    rw [errorsAt_congr (E := F) (E' := E) (g := ⟨i, false⟩) (g' := ⟨i, false⟩) (fun q => ⟨before i _ (by simp [Bit.line]), before i _ (by simp [Bit.line])⟩),
      errorsAt_congr (E := F) (E' := E) (g := ⟨i, true⟩) (g' := ⟨i, true⟩) (fun q => ⟨before i _ (by simp [Bit.line]), before i _ (by simp [Bit.line])⟩),
      misread_congr (E := F) (E' := E) (i := i) (i' := i) (fun k => before i _ (by simp [Bit.line]))]

private theorem allOps_append (a c : List Step) : allOps (a ++ c) = allOps a ++ allOps c := by simp [allOps]
private theorem allOps_tick : allOps [⟨[], []⟩] = [] := rfl

private theorem steps_length {g : List (List Op)} {c : List Line} {s : List Step} (h : steps g c = some s) : s.length = c.length := by
  induction c generalizing g s with
  | nil =>
    cases g with
    | nil => obtain rfl : [] = s := by simpa [steps] using h
             rfl
    | cons => simp [steps] at h
  | cons l c ih =>
    cases g with
    | nil => simp [steps] at h
    | cons g₀ g =>
      simp only [steps, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
      obtain ⟨x, hx, y, hy, rfl⟩ := h
      simp [ih hy]

namespace Straight
variable {n : ℕ} {a c : Straight}

theorem Right.tick (h : a.Right n) : a.tick.Right n := fun op hop => h op (by simpa [Straight.tick, allOps_append, allOps_tick] using hop)
theorem Right.then (h : a.Right n) (h' : c.Right n) : (a.then c).Right n := fun op hop => by
  have : op ∈ allOps a.does ∨ op ∈ allOps c.does := by simpa [Straight.then, allOps_append, allOps_cons] using hop
  exact this.elim (h op) (h' op)
theorem Right.physical (h : a.Right n) (E : Errors) (i : ℕ) : ∀ op ∈ withErrors n E i a.does, op.physical n := fun _ hop =>
  (withErrors_mem hop).elim (fun h' => (h _ h').2) id
theorem Right.after (h : a.Right n) (E : Errors) (i : ℕ) (p : Pos) : Clifford.after (withErrors n E i a.does) p = Clifford.after (allOps a.does) p := by
  rw [← after_ideal (withErrors n E i a.does), ideal_withErrors fun op hop => (h op hop).1]

theorem tick_ops : allOps a.tick.does = allOps a.does := by simp [Straight.tick, allOps_append, allOps_tick]
theorem then_ops : allOps (a.then c).does = allOps a.does ++ allOps c.does := by simp [Straight.then, allOps_append, allOps_cons]
theorem then_tick : (a.then c).tick = a.then c.tick := by simp [Straight.then, Straight.tick]
theorem then_then (d : Straight) : (a.then c).then d = a.then (c.then d) := by simp [Straight.then, Nat.add_assoc]
end Straight

/-! ## Results stay -/

theorem after_recs (c : List Op) (p : Pos) : p.recs ≤ (Clifford.after c p).recs := by
  induction c generalizing p with
  | nil => exact le_rfl
  | cons op c ih => exact le_trans (by cases op <;> simp [Op.next]) (ih (op.next p))

/-- These operations do not change the first `k` results. -/
def Keeps (k : ℕ) (c : List Op) : Prop := ∀ p b, k ≤ p.recs → ∀ b' ∈ Clifford.branches 0 c p b, ∀ m < k, b'.recs m = b.recs m

theorem Keeps.append {k : ℕ} {x y : List Op} (hx : Keeps k x) (hy : Keeps k y) : Keeps k (x ++ y) := fun p b hp b' hb' m hm => by
  rw [branches_append, List.mem_flatMap] at hb'
  obtain ⟨b₁, h1, h2⟩ := hb'
  rw [hy _ _ (hp.trans (after_recs x p)) b' h2 m hm, hx p b hp b₁ h1 m hm]

theorem Keeps.nil (k : ℕ) : Keeps k [] := fun p b _ b' hb' m _ => by rw [List.mem_singleton.1 hb']

theorem Keeps.one {k : ℕ} {op : Op} (h : op ≠ .flip) : Keeps k [op] := fun p b hp b' hb' m hm => by
  simp only [Clifford.branches, List.mem_flatMap, List.mem_singleton] at hb'
  obtain ⟨b₁, h1, rfl⟩ := hb'
  have ne : m ≠ p.recs := by omega
  cases op <;> simp only [Op.act, List.mem_cons, List.not_mem_nil, or_false] at h1
  case flip => exact absurd rfl h
  case measure => rcases h1 with rfl | rfl <;> simp [Branch.measure, toggle, only, ne]
  case reset => rcases h1 with rfl | rfl <;> simp [Branch.reset]
  case pad => subst h1; simp [toggle, only, ne]
  all_goals subst h1; rfl

theorem Keeps.measure {k : ℕ} (neg : Bool) (P : Product) (x : List Op) (h : x = [] ∨ x = [.flip]) : Keeps k (.measure neg P :: x) := by
  rcases h with rfl | rfl
  · exact Keeps.one (by simp)
  · intro p b hp b' hb' m hm
    have ne : m ≠ p.recs := by omega
    simp only [Clifford.branches, Op.act, Op.next, List.flatMap_cons, List.flatMap_nil, List.append_nil, List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil, or_false] at hb'
    rcases hb' with rfl | rfl <;> simp [Branch.measure, toggle, only, ne]

theorem Keeps.all {k : ℕ} {c : List Op} (h : ∀ op ∈ c, op ≠ .flip) : Keeps k c := by
  induction c with
  | nil => exact Keeps.nil k
  | cons op c ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at h
    exact (Keeps.one h.1).append (ih h.2)

theorem Keeps.errorsAt {k : ℕ} (E : Errors) (g : Gap) (n : ℕ) : Keeps k (Noise.errorsAt E g n) := Keeps.all fun op hop e => by
  subst e
  simp only [Noise.errorsAt, List.mem_flatMap, List.mem_append] at hop
  obtain ⟨q, -, h | h⟩ := hop <;> split_ifs at h <;> simp at h

theorem Keeps.misread {k : ℕ} (E : Errors) (i : ℕ) {c : List Op} (h : ∀ op ∈ c, op.isFault = false) (j : ℕ) : Keeps k (Noise.misread E i j c) := by
  induction c generalizing j with
  | nil => exact Keeps.nil k
  | cons op c ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at h
    have other : op ≠ .flip → Keeps k (op :: Noise.misread E i j c) := fun ne => (Keeps.one ne).append (ih h.2 j)
    cases op with
    | measure neg P =>
      have := (Keeps.measure (k := k) neg P (if E (.result i j) = 1 then [.flip] else []) (by split_ifs <;> simp)).append (ih h.2 (j + 1))
      simpa [Noise.misread] using this
    | flip => simp [Op.isFault] at h
    | _ => exact other (by simp)

theorem Keeps.withErrors {k n : ℕ} (E : Errors) {c : List Step} (h : ∀ op ∈ allOps c, op.isFault = false) (i : ℕ) : Keeps k (Noise.withErrors n E i c) := by
  induction c generalizing i with
  | nil => exact Keeps.errorsAt E _ n
  | cons s c ih =>
    rw [allOps_cons] at h
    simp only [List.mem_append] at h
    have h2 : ∀ op ∈ s.second, op ≠ .flip := fun op hop e => by have := h op (.inr (.inl hop)); subst e; simp [Op.isFault] at this
    exact (Keeps.errorsAt E _ n).append ((Keeps.misread E i (fun op hop => h op (.inl hop)) 0).append
      ((Keeps.errorsAt E _ n).append ((Keeps.all h2).append (ih (fun op hop => h op (.inr (.inr hop))) (i + 1)))))

/-! ## The mean after a part -/

section After
variable {M : Model} {V : Values} {resting : List ℕ} {n : ℕ} {a c : Straight} {p : Pos} {b : Branch} {f g : Branch → ℝ} {B : ℝ}

theorem Model.after_nonneg (h : ∀ b, 0 ≤ f b) : 0 ≤ M.after V resting n a p b f := meanOver_nonneg _ fun _ => average_nonneg _ h
theorem Model.after_le (h : ∀ b, 0 ≤ f b ∧ f b ≤ B) : M.after V resting n a p b f ≤ B :=
  meanOver_le _ fun _ => ⟨average_nonneg _ fun b => (h b).1, average_le _ ((h b).1.trans (h b).2) fun b => (h b).2⟩

theorem Model.after_add {B' : ℝ} (h : ∀ b, 0 ≤ f b ∧ f b ≤ B) (h' : ∀ b, 0 ≤ g b ∧ g b ≤ B') :
    M.after V resting n a p b (fun b => f b + g b) = M.after V resting n a p b f + M.after V resting n a p b g := by
  show meanOver _ _ = meanOver _ _ + meanOver _ _
  rw [← meanOver_add _ (B := B) (B' := B') (fun _ => ⟨average_nonneg _ fun b => (h b).1, average_le _ ((h b).1.trans (h b).2) fun b => (h b).2⟩)
    fun _ => ⟨average_nonneg _ fun b => (h' b).1, average_le _ ((h' b).1.trans (h' b).2) fun b => (h' b).2⟩]
  simp only [average_add]

/-- Only courses of events count that can happen, and they have the results that were there before. -/
theorem Model.after_congr (ha : a.Right n) (h : ∀ b', norm n b'.state ≠ 0 → (∀ m < p.recs, b'.recs m = b.recs m) → f b' = g b') :
    M.after V resting n a p b f = M.after V resting n a p b g :=
  meanOver_congr _ fun E _ => average_congr fun b' hb' h0 => h b' h0 fun m hm => Keeps.withErrors E (fun op hop => (ha op hop).1) 0 p b le_rfl b' hb' m hm

theorem Model.after_const (ha : a.Right n) (hb : norm n b.state ≠ 0) (x : ℝ) : M.after V resting n a p b (fun _ => x) = x := by
  have one : ∀ E, average n (Clifford.branches 0 (withErrors n E 0 a.does) p b) (fun _ => x) = x := fun E => by
    have ne : (((withErrors n E 0 a.does).map Op.factor).foldr (· * ·) 1 : ℤ) * (norm n b.state : ℝ) ≠ 0 :=
      mul_ne_zero (by exact_mod_cast factors_ne (ha.physical E 0)) (by exact_mod_cast hb)
    rw [average, List.sum_map_mul_right, lengths_total (ha.physical E 0)]
    exact mul_div_cancel_left₀ x ne
  show meanOver _ _ = x
  simp only [one, meanOver_const]

/-- **`a; c` is first `a` and then `c`**, each with its own noise. -/
theorem Model.after_then (ha : a.Right n) (hc : c.Right n) (h : ∀ b, 0 ≤ f b ∧ f b ≤ B) :
    M.after V resting n (a.then c) p b f = M.after V resting n a.tick p b fun b' => M.after V resting n c (Clifford.after (allOps a.does) p) b' f := by
  have hB : 0 ≤ B := (h b).1.trans (h b).2
  have bounds : ∀ l : List Branch, 0 ≤ average n l f ∧ average n l f ≤ B := fun l => ⟨average_nonneg _ fun b => (h b).1, average_le _ hB fun b => (h b).2⟩
  have hk : (clean a.circuit).length + 1 = 0 + (a.does.length + 1) := by rw [steps_length a.is]; omega
  show meanOver (M.errors V resting (a.circuit ++ .line .tick :: c.circuit)) _ = _
  rw [errors_append, meanOver_plus _ _ fun _ => bounds _]
  refine meanOver_congr _ fun E hE => ?_
  rw [meanOver_map _ _ fun _ => bounds _]
  have split : ∀ E', withErrors n (E + laterBy ((clean a.circuit).length + 1) E') 0 (a.then c).does = withErrors n E 0 a.tick.does ++ withErrors n E' 0 c.does := fun E' => by
    rw [hk]
    exact withErrors_append n a.does c.does 0 fun b hb => errors_early hE (by omega)
  have two : ∀ E', average n (Clifford.branches 0 (withErrors n (E + laterBy ((clean a.circuit).length + 1) E') 0 (a.then c).does) p b) f =
      average n (Clifford.branches 0 (withErrors n E 0 a.tick.does) p b) fun b' => average n (Clifford.branches 0 (withErrors n E' 0 c.does) (Clifford.after (allOps a.does) p) b') f := fun E' => by
    rw [split, average_append (ha.tick.physical E 0) (hc.physical E' 0), ha.tick.after, Straight.tick_ops]
  simp only [two]
  exact (average_over _ _ fun _ _ => bounds _).symm

end After

/-! ## Programs with decisions -/

namespace Deciding
variable {M : Model} {V : Values} {resting : List ℕ} {n : ℕ} {a : Straight} {r yes no : Deciding} {e : (ℕ → Bool) → Bool} {p : Pos} {b : Branch} {f g : Branch → ℝ} {B : ℝ}

theorem mean_bounds (h : ∀ b, 0 ≤ f b ∧ f b ≤ B) : ∀ (r : Deciding) p b, 0 ≤ r.mean M V resting n p b f ∧ r.mean M V resting n p b f ≤ B
  | .ends _, _, _ => ⟨Model.after_nonneg fun b => (h b).1, Model.after_le h⟩
  | .decide a e yes no, p, b => by
    have : ∀ b' : Branch, 0 ≤ (if e b'.recs then yes.mean M V resting n (after (allOps a.does) p) b' f else no.mean M V resting n (after (allOps a.does) p) b' f) ∧
        (if e b'.recs then yes.mean M V resting n (after (allOps a.does) p) b' f else no.mean M V resting n (after (allOps a.does) p) b' f) ≤ B := fun b' => by
      split_ifs
      · exact mean_bounds h yes _ b'
      · exact mean_bounds h no _ b'
    exact ⟨Model.after_nonneg fun b => (this b).1, Model.after_le this⟩

theorem Right.from (ha : a.Right n) (h : r.Right n (after (allOps a.does) p)) : (r.from a).Right n p := by
  cases r with
  | ends c => exact ha.then h
  | decide c e yes no =>
    obtain ⟨h1, h2, h3, h4⟩ := h
    simp only [Deciding.from, Deciding.Right, Straight.then_ops, after_append]
    exact ⟨ha.then h1, h2, h3, h4⟩

theorem mean_congr : ∀ (r : Deciding) {p : Pos} {b : Branch}, r.Right n p → (∀ b', norm n b'.state ≠ 0 → (∀ m < p.recs, b'.recs m = b.recs m) → f b' = g b') →
    r.mean M V resting n p b f = r.mean M V resting n p b g
  | .ends _, _, _, hr, h => Model.after_congr hr h
  | .decide a e yes no, p, b, ⟨h1, _, h3, h4⟩, h => Model.after_congr h1.tick fun b' _ hb' => by
    have more : ∀ b'', norm n b''.state ≠ 0 → (∀ m < (after (allOps a.does) p).recs, b''.recs m = b'.recs m) → f b'' = g b'' := fun b'' h0 hb'' =>
      h b'' h0 fun m hm => (hb'' m (lt_of_lt_of_le hm (after_recs _ p))).trans (hb' m hm)
    split_ifs
    · exact mean_congr yes h3 more
    · exact mean_congr no h4 more

theorem mean_add {B' : ℝ} (h : ∀ b, 0 ≤ f b ∧ f b ≤ B) (h' : ∀ b, 0 ≤ g b ∧ g b ≤ B') : ∀ (r : Deciding) p b,
    r.mean M V resting n p b (fun b => f b + g b) = r.mean M V resting n p b f + r.mean M V resting n p b g
  | .ends _, _, _ => Model.after_add h h'
  | .decide a e yes no, p, b => by
    simp only [mean]
    rw [← Model.after_add (B := B) (B' := B') (fun b' => by split_ifs <;> exact mean_bounds h _ _ b') fun b' => by split_ifs <;> exact mean_bounds h' _ _ b']
    congr 1
    funext b'
    split_ifs <;> exact mean_add h h' _ _ b'

theorem mean_const (x : ℝ) : ∀ (r : Deciding) {p : Pos} {b : Branch}, r.Right n p → norm n b.state ≠ 0 → r.mean M V resting n p b (fun _ => x) = x
  | .ends _, _, _, hr, hb => Model.after_const hr hb x
  | .decide a e yes no, p, b, ⟨h1, _, h3, h4⟩, hb => by
    rw [mean, Model.after_congr h1.tick (g := fun _ => x) fun b' h0 _ => by split_ifs <;> exact mean_const x _ ‹_› h0]
    exact Model.after_const h1.tick hb x

/-- First `a`, and then the program. -/
theorem mean_from (ha : a.Right n) (hr : r.Right n (after (allOps a.does) p)) (h : ∀ b, 0 ≤ f b ∧ f b ≤ B) :
    (r.from a).mean M V resting n p b f = M.after V resting n a.tick p b fun b' => r.mean M V resting n (after (allOps a.does) p) b' f := by
  cases r with
  | ends c => exact Model.after_then ha hr h
  | decide c e yes no =>
    simp only [Deciding.from, mean, Straight.then_tick, Straight.then_ops, after_append]
    exact Model.after_then ha hr.1.tick (B := B) fun b' => by split_ifs <;> exact mean_bounds h _ _ b'

/-- **H-if**, for the mean of a number: `if e: yes else: no` after `a` is worth what `a; yes` is worth where `e` holds, plus what `a; no` is worth where it does not. -/
theorem mean_if (right : (Deciding.decide a e yes no).Right n p) (h : ∀ b, 0 ≤ f b ∧ f b ≤ B) :
    (Deciding.decide a e yes no).mean M V resting n p b f = (yes.from a).mean M V resting n p b (fun b => if e b.recs then f b else 0) +
      (no.from a).mean M V resting n p b fun b => if e b.recs then 0 else f b := by
  obtain ⟨h1, h2, h3, h4⟩ := right
  have hB : 0 ≤ B := (h b).1.trans (h b).2
  have k1 : ∀ b : Branch, 0 ≤ (if e b.recs then f b else 0) ∧ (if e b.recs then f b else 0) ≤ B := fun b => by split_ifs; exacts [h b, ⟨le_rfl, hB⟩]
  have k2 : ∀ b : Branch, 0 ≤ (if e b.recs then 0 else f b) ∧ (if e b.recs then 0 else f b) ≤ B := fun b => by split_ifs; exacts [⟨le_rfl, hB⟩, h b]
  rw [mean_from h1 h3 k1, mean_from h1 h4 k2, ← Model.after_add (mean_bounds k1 yes _) (mean_bounds k2 no _), mean]
  refine Model.after_congr h1.tick fun b' h0 _ => ?_
  have same : ∀ b'' : Branch, (∀ m < (after (allOps a.does) p).recs, b''.recs m = b'.recs m) → e b''.recs = e b'.recs := fun b'' hb => h2 _ _ hb
  by_cases he : e b'.recs = true
  · have h5 : yes.mean M V resting n (after (allOps a.does) p) b' (fun b => if e b.recs then f b else 0) = yes.mean M V resting n (after (allOps a.does) p) b' f :=
      mean_congr yes h3 fun b'' _ hb => by rw [same b'' hb, if_pos he]
    have h6 : no.mean M V resting n (after (allOps a.does) p) b' (fun b => if e b.recs then 0 else f b) = 0 := by
      rw [mean_congr no h4 (g := fun _ => 0) fun b'' _ hb => by rw [same b'' hb, if_pos he]]; exact mean_const 0 no h4 h0
    rw [if_pos he, h5, h6, add_zero]
  · have h5 : no.mean M V resting n (after (allOps a.does) p) b' (fun b => if e b.recs then 0 else f b) = no.mean M V resting n (after (allOps a.does) p) b' f :=
      mean_congr no h4 fun b'' _ hb => by rw [same b'' hb, if_neg he]
    have h6 : yes.mean M V resting n (after (allOps a.does) p) b' (fun b => if e b.recs then f b else 0) = 0 := by
      rw [mean_congr yes h3 (g := fun _ => 0) fun b'' _ hb => by rw [same b'' hb, if_neg he]]; exact mean_const 0 yes h3 h0
    rw [if_neg he, h5, h6, zero_add]

/-- **H-later**: for a number that the results of `a` say, it does not matter what happens after `a`. -/
theorem mean_later (right : (Deciding.decide a e yes no).Right n p)
    (known : ∀ b b' : Branch, (∀ m < (after (allOps a.does) p).recs, b'.recs m = b.recs m) → norm n b.state ≠ 0 → norm n b'.state ≠ 0 → f b' = f b) :
    (Deciding.decide a e yes no).mean M V resting n p b f = (Deciding.ends a.tick).mean M V resting n p b f := by
  obtain ⟨h1, -, h3, h4⟩ := right
  refine Model.after_congr h1.tick fun b' h0 _ => ?_
  split_ifs
  · rw [mean_congr yes h3 (g := fun _ => f b') fun b'' h0' hb => known b' b'' hb h0 h0']; exact mean_const _ yes h3 h0
  · rw [mean_congr no h4 (g := fun _ => f b') fun b'' h0' hb => known b' b'' hb h0 h0']; exact mean_const _ no h4 h0

end Deciding

/-! ## Probabilities of events about the final state -/

theorem part_mono {n : ℕ} {Ps : List Product} {φ χ : List Bool → Prop} (h : ∀ v, φ v → χ v) (ψ : Clifford.State) : part n Ps φ ψ ≤ part n Ps χ ψ := by
  induction Ps generalizing φ χ ψ with
  | nil =>
    simp only [part]
    have := norm_nonneg n ψ
    by_cases h1 : φ []
    · rw [if_pos h1, if_pos (h _ h1)]
    · rw [if_neg h1]; split_ifs <;> omega
  | cons P Ps ih => exact Int.add_le_add (ih (fun v => h _) _) (ih (fun v => h _) _)

theorem part_none {n : ℕ} {Ps : List Product} (ψ : Clifford.State) : part n Ps (fun _ => False) ψ = 0 := by
  induction Ps generalizing ψ with
  | nil => simp [part]
  | cons P Ps ih => simp [part, ih]

theorem part_bounds {n : ℕ} {Ps : List Product} (hP : ∀ P ∈ Ps, ∀ a ∈ P, a.qubit < n) (φ : List Bool → Prop) (ψ : Clifford.State) :
    0 ≤ part n Ps φ ψ ∧ part n Ps φ ψ ≤ 4 ^ Ps.length * norm n ψ :=
  ⟨part_none (n := n) (Ps := Ps) ψ ▸ part_mono (fun _ => False.elim) ψ, part_all Ps hP ψ ▸ part_mono (fun _ _ => trivial) ψ⟩

section Chance
variable {M : Model} {V : Values} {resting : List ℕ} {n : ℕ} {start : Start} {ψ : Clifford.State} {Ps : List Product} {φ : (ℕ → Bool) → List Bool → Prop}

theorem holdsIn_bounds (hP : ∀ P ∈ Ps, ∀ a ∈ P, a.qubit < n) (φ : (ℕ → Bool) → List Bool → Prop) (b : Branch) : 0 ≤ holdsIn n Ps φ b ∧ holdsIn n Ps φ b ≤ 1 := by
  have h := part_bounds hP (φ b.recs) b.state
  have h1 : (0 : ℝ) ≤ part n Ps (φ b.recs) b.state := by exact_mod_cast h.1
  have h2 : (part n Ps (φ b.recs) b.state : ℝ) ≤ 4 ^ Ps.length * norm n b.state := by exact_mod_cast h.2
  exact ⟨div_nonneg h1 (h1.trans h2), div_le_one_of_le₀ h2 (h1.trans h2)⟩

/-- For a program without decisions, this is the probability of `FinalState.lean`. -/
theorem Deciding.chance_ends (hP : ∀ P ∈ Ps, ∀ a ∈ P, a.qubit < n) (a : Straight) (results : List Bool) :
    (Deciding.ends a).chance M V resting n start ψ Ps φ = M.chance resting n start a.does a.circuit V Ps ψ results φ := by
  show meanOver _ _ = ∑' E, _
  refine tsum_congr fun E => ?_
  congr 1
  show average n (Clifford.branches 0 (withErrors n E 0 a.does) { recs := start.length } (start.branch ψ)) (holdsIn n Ps φ) = _
  obtain ⟨h1, h2⟩ := pads_branches 0 start {} ⟨fun _ => false, fun _ => false, ψ⟩
  have e : finalState n start a.does E ψ = Clifford.branches 0 (withErrors n E 0 a.does) { recs := start.length } (start.branch ψ) := by
    rw [finalState, branches_append, h1, h2, List.flatMap_cons, List.flatMap_nil, List.append_nil]
    simp [Start.branch]
  rw [born, e]; unfold average
  generalize Clifford.branches 0 (withErrors n E 0 a.does) { recs := start.length } (start.branch ψ) = l
  push_cast
  rw [mul_comm (4 ^ Ps.length : ℝ), ← div_div, div_right_comm]
  simp only [List.map_map, Function.comp_def, Rat.cast_intCast]
  congr 1
  rw [div_eq_mul_inv, ← List.sum_map_mul_right]
  congr 1
  refine List.map_congr_left fun b _ => ?_
  by_cases h0 : norm n b.state = 0
  · have := part_bounds hP (φ b.recs) b.state
    rw [h0, mul_zero] at this
    simp [h0, le_antisymm this.2 this.1]
  · have : (norm n b.state : ℝ) ≠ 0 := by exact_mod_cast h0
    rw [holdsIn]; field_simp

theorem holdsIn_if (e : (ℕ → Bool) → Bool) (b : Branch) :
    holdsIn n Ps (fun r v => e r = true ∧ φ r v) b = (if e b.recs then holdsIn n Ps φ b else 0) ∧
      holdsIn n Ps (fun r v => e r = false ∧ φ r v) b = if e b.recs then 0 else holdsIn n Ps φ b := by
  cases h : e b.recs <;> simp [holdsIn, h, part_none]

/-- **H-if**: the probability of `φ` after `a; if e: yes else: no` is that of `e ∧ φ` after `a; yes`, plus that of `¬e ∧ φ` after `a; no`.  `e` is a condition on
results of `a`, and it is still true or false at the end, because nothing changes a result.  Where `yes` or `no` has decisions of its own, the rule is used again. -/
theorem Deciding.H_if {a : Straight} {e : (ℕ → Bool) → Bool} {yes no : Deciding} (hP : ∀ P ∈ Ps, ∀ a ∈ P, a.qubit < n)
    (right : (Deciding.decide a e yes no).Right n { recs := start.length }) : (Deciding.decide a e yes no).chance M V resting n start ψ Ps φ =
      (yes.from a).chance M V resting n start ψ Ps (fun r v => e r = true ∧ φ r v) + (no.from a).chance M V resting n start ψ Ps fun r v => e r = false ∧ φ r v := by
  have := Deciding.mean_if (M := M) (V := V) (resting := resting) (b := start.branch ψ) right (holdsIn_bounds hP φ)
  unfold Deciding.chance
  rw [this]
  congr 2 <;> funext b
  · exact (holdsIn_if e b).1.symm
  · exact (holdsIn_if e b).2.symm

/-- The probability of a statement about the results. -/
theorem holdsIn_results {φ : (ℕ → Bool) → Prop} [DecidablePred φ] {b : Branch} (h : norm n b.state ≠ 0) : holdsIn n [] (fun r _ => φ r) b = if φ b.recs then 1 else 0 := by
  have : (norm n b.state : ℝ) ≠ 0 := by exact_mod_cast h
  by_cases h1 : φ b.recs <;> simp [holdsIn, part, h1, this]

/-- **H-later**: what happens after `a` does not change the probability of a statement about results of `a`. -/
theorem Deciding.H_later {a : Straight} {e : (ℕ → Bool) → Bool} {yes no : Deciding} (right : (Deciding.decide a e yes no).Right n { recs := start.length })
    {φ : (ℕ → Bool) → Bool} (known : About (after (allOps a.does) { recs := start.length }).recs φ) :
    (Deciding.decide a e yes no).chance M V resting n start ψ [] (fun r _ => φ r = true) = (Deciding.ends a.tick).chance M V resting n start ψ [] fun r _ => φ r = true :=
  Deciding.mean_later right fun b b' h h0 h0' => by rw [holdsIn_results h0, holdsIn_results h0', known _ _ h]

/-- **H-mean**: the mean of a number `N ≤ m` of the results is the sum of the probabilities of `1 ≤ N`, …, `m ≤ N`. -/
theorem Deciding.H_mean {r : Deciding} (right : r.Right n { recs := start.length }) {N : (ℕ → Bool) → ℕ} {m : ℕ} (most : ∀ r, N r ≤ m) :
    r.expect M V resting n start ψ N = ∑ j ∈ Finset.range m, r.chance M V resting n start ψ [] fun r _ => j + 1 ≤ N r := by
  have count : ∀ k, k ≤ m → (k : ℝ) = ∑ j ∈ Finset.range m, if j + 1 ≤ k then (1 : ℝ) else 0 := fun k hk => by
    rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.sum_const, nsmul_eq_mul, mul_one]
    congr 1
    rw [show (Finset.range m).filter (fun j => j + 1 ≤ k) = Finset.range k from by ext j; simp; omega, Finset.card_range]
  have bound : ∀ (j : ℕ) (b : Branch), 0 ≤ (if j + 1 ≤ N b.recs then (1 : ℝ) else 0) ∧ (if j + 1 ≤ N b.recs then (1 : ℝ) else 0) ≤ 1 := fun j b => by split_ifs <;> simp
  have sum : ∀ k, r.mean M V resting n { recs := start.length } (start.branch ψ) (fun b => ∑ j ∈ Finset.range k, if j + 1 ≤ N b.recs then (1 : ℝ) else 0) =
      ∑ j ∈ Finset.range k, r.mean M V resting n { recs := start.length } (start.branch ψ) fun b => if j + 1 ≤ N b.recs then (1 : ℝ) else 0 := fun k => by
    induction k with
    | zero =>
      have : r.mean M V resting n { recs := start.length } (start.branch ψ) (fun _ => (0 : ℝ)) = 0 := by
        have := (Deciding.mean_bounds (M := M) (V := V) (resting := resting) (n := n) (B := 0) (f := fun _ => 0) (fun _ => ⟨le_rfl, le_rfl⟩) r { recs := start.length } (start.branch ψ))
        exact le_antisymm this.2 this.1
      simpa using this
    | succ k ih =>
      simp only [Finset.sum_range_succ]
      rw [← ih, ← Deciding.mean_add (B := k) (B' := 1) (fun b => ⟨Finset.sum_nonneg fun j _ => (bound j b).1, ?_⟩) (bound k)]
      calc _ ≤ ∑ j ∈ Finset.range k, (1 : ℝ) := Finset.sum_le_sum fun j _ => (bound j b).2
        _ = k := by simp
  calc r.expect M V resting n start ψ N = r.mean M V resting n { recs := start.length } (start.branch ψ) (fun b => ∑ j ∈ Finset.range m, if j + 1 ≤ N b.recs then (1 : ℝ) else 0) := by
        unfold Deciding.expect; congr 1; funext b; exact count _ (most _)
    _ = _ := (sum m).trans (Finset.sum_congr rfl fun j _ => Deciding.mean_congr r right fun b h0 _ => (holdsIn_results (φ := fun r => j + 1 ≤ N r) h0).symm)

/-! ### Loops -/

theorem Deciding.still_about {a : Straight} {again : ℕ → (ℕ → Bool) → Bool} {left : ℕ} : ∀ {j k : ℕ} {p : Pos}, (Deciding.turns a again j left).Right n p → k < left →
    About (after (allOps (a.times k).does) p).recs (Deciding.still again j k) := by
  induction left with
  | zero => intro j k p _ h; omega
  | succ left ih =>
    intro j k p ⟨h1, h2, h3, _⟩ hk
    cases k with
    | zero => exact h2
    | succ k =>
      intro r r' h
      simp only [Straight.times, Straight.then_ops, after_append] at h
      rw [Deciding.still, Deciding.still, h2 r r' fun m hm => h m (lt_of_lt_of_le hm (after_recs _ _)), ih h3 (by omega) r r' h]

theorem Straight.Right.times {a : Straight} (h : a.Right n) : ∀ k, (a.times k).Right n
  | 0 => h
  | k + 1 => h.then (h.times k)

theorem Deciding.turns_right {a : Straight} {again : ℕ → (ℕ → Bool) → Bool} {j left : ℕ} {p : Pos} (h : (Deciding.turns a again j left).Right n p) : a.Right n := by
  cases left with
  | zero => exact h
  | succ left => exact h.1

/-- The loop has at least `k + 2` turns with the same probability with which `again` holds after `k + 1` turns without a decision. -/
theorem Deciding.mean_still {a : Straight} {again : ℕ → (ℕ → Bool) → Bool} {left : ℕ} : ∀ {j k : ℕ} {p : Pos} {b : Branch}, (Deciding.turns a again j left).Right n p → k < left →
    (Deciding.turns a again j left).mean M V resting n p b (fun b => if Deciding.still again j k b.recs then 1 else 0) =
      (Deciding.ends (a.times k).tick).mean M V resting n p b fun b => if Deciding.still again j k b.recs then 1 else 0 := by
  have bound : ∀ (e : (ℕ → Bool) → Bool) (b : Branch), 0 ≤ (if e b.recs then (1 : ℝ) else 0) ∧ (if e b.recs then (1 : ℝ) else 0) ≤ 1 := fun e b => by split_ifs <;> simp
  induction left with
  | zero => intro j k p b _ h; omega
  | succ left ih =>
    intro j k p b right hk
    have ⟨h1, h2, h3, h4⟩ := right
    cases k with
    | zero => exact Deciding.mean_later right fun b b' h _ _ => congrArg (fun x : Bool => if x = true then (1 : ℝ) else 0) (h2 _ _ h)
    | succ k =>
      have h5 : (Deciding.ends (a.times k).tick).Right n (after (allOps a.does) p) := (h1.times k).tick
      have e : (Deciding.ends (a.times (k + 1)).tick) = (Deciding.ends (a.times k).tick).from a := by
        rw [Straight.times, Straight.then_tick]; rfl
      rw [e, Deciding.mean_from h1 h5 (bound _), Deciding.turns, Deciding.mean]
      refine Model.after_congr h1.tick fun b' h0 _ => ?_
      have same : ∀ b'' : Branch, (∀ m < (after (allOps a.does) p).recs, b''.recs m = b'.recs m) → again j b''.recs = again j b'.recs := fun b'' hb => h2 _ _ hb
      by_cases he : again j b'.recs = true
      · have more : ∀ r : Deciding, r.Right n (after (allOps a.does) p) → r.mean M V resting n (after (allOps a.does) p) b' (fun b => if Deciding.still again j (k + 1) b.recs then 1 else 0) =
            r.mean M V resting n (after (allOps a.does) p) b' fun b => if Deciding.still again (j + 1) k b.recs then 1 else 0 := fun r hr =>
          Deciding.mean_congr r hr fun b'' _ hb => by simp only [Deciding.still, same b'' hb, he, Bool.true_and]
        rw [if_pos he, more _ h3, more _ h5]
        exact ih h3 (by omega)
      · have none : ∀ r : Deciding, r.Right n (after (allOps a.does) p) → r.mean M V resting n (after (allOps a.does) p) b' (fun b => if Deciding.still again j (k + 1) b.recs then 1 else 0) = 0 := fun r hr => by
          rw [Deciding.mean_congr r hr (g := fun _ => 0) fun b'' _ hb => by simp [Deciding.still, same b'' hb, he]]
          exact Deciding.mean_const 0 r hr h0
        rw [if_neg he, none _ h4, none _ h5]

theorem Deciding.turnsOf_most (again : ℕ → (ℕ → Bool) → Bool) (left : ℕ) : ∀ j r, 1 ≤ Deciding.turnsOf again j left r ∧ Deciding.turnsOf again j left r ≤ left + 1 := by
  induction left with
  | zero => intro j r; simp [Deciding.turnsOf]
  | succ left ih => intro j r; have := ih (j + 1) r; rw [Deciding.turnsOf]; split_ifs <;> omega

theorem Deciding.turnsOf_still (again : ℕ → (ℕ → Bool) → Bool) {left : ℕ} : ∀ {j k : ℕ} (r : ℕ → Bool), k < left →
    (k + 1 + 1 ≤ Deciding.turnsOf again j left r ↔ Deciding.still again j k r = true) := by
  induction left with
  | zero => intro j k r h; omega
  | succ left ih =>
    intro j k r hk
    have least := (Deciding.turnsOf_most again left (j + 1) r).1
    cases k with
    | zero => rw [Deciding.turnsOf, Deciding.still]; split_ifs with h <;> simp [h]; omega
    | succ k =>
      rw [Deciding.turnsOf, Deciding.still, Bool.and_eq_true]
      split_ifs with h
      · simp only [h, true_and, ← ih (j := j + 1) (k := k) r (by omega)]; omega
      · simp [h]

/-- The counter of a loop whose body adds 1 -/
theorem Deciding.counter_turns {a : Straight} (one : a.adds = 1) (again : ℕ → (ℕ → Bool) → Bool) (left : ℕ) : ∀ j r,
    (Deciding.turns a again j left).counter r = Deciding.turnsOf again j left r := by
  induction left with
  | zero => intro j r; exact one
  | succ left ih =>
    intro j r
    rw [Deciding.turns, Deciding.counter, Deciding.turnsOf, one, ih]
    split_ifs
    · omega
    · rfl

/-- **H-turns**, from H-mean and H-later: if the body adds 1 to the counter, the mean of the counter of a loop with at most `left + 1` turns is 1, plus the probability that `again` holds after 1 turn,
plus the probability that it holds after each of 2 turns, and so on.  The terms are about circuits without decisions. -/
theorem Deciding.H_turns {a : Straight} (one : a.adds = 1) {again : ℕ → (ℕ → Bool) → Bool} {left : ℕ} (hψ : norm n ψ ≠ 0) (right : (Deciding.turns a again 0 left).Right n { recs := start.length }) :
    (Deciding.turns a again 0 left).expect M V resting n start ψ (Deciding.turns a again 0 left).counter =
      1 + ∑ k ∈ Finset.range left, (Deciding.ends (a.times k).tick).chance M V resting n start ψ [] fun r _ => Deciding.still again 0 k r = true := by
  rw [show (Deciding.turns a again 0 left).counter = Deciding.turnsOf again 0 left from funext (Deciding.counter_turns one again left 0), Deciding.H_mean right fun r => (Deciding.turnsOf_most again left 0 r).2, Finset.sum_range_succ', add_comm]
  congr 1
  · unfold Deciding.chance
    rw [Deciding.mean_congr _ right (g := fun _ => 1) fun b h0 _ => by
      rw [holdsIn_results (φ := fun r => 0 + 1 ≤ Deciding.turnsOf again 0 left r) h0, if_pos (Deciding.turnsOf_most again left 0 b.recs).1]]
    exact Deciding.mean_const 1 _ right hψ
  · refine Finset.sum_congr rfl fun k hk => ?_
    have hk := Finset.mem_range.1 hk
    have h5 : (Deciding.ends (a.times k).tick).Right n { recs := start.length } := ((Deciding.turns_right right).times k).tick
    unfold Deciding.chance
    rw [Deciding.mean_congr _ right (g := fun b => if Deciding.still again 0 k b.recs then 1 else 0) fun b h0 _ => by
        rw [holdsIn_results (φ := fun r => k + 1 + 1 ≤ Deciding.turnsOf again 0 left r) h0]; simp only [Deciding.turnsOf_still again b.recs hk],
      Deciding.mean_congr _ h5 (g := fun b => if Deciding.still again 0 k b.recs then 1 else 0) fun b h0 _ => holdsIn_results (φ := fun r => Deciding.still again 0 k r = true) h0]
    exact Deciding.mean_still right hk

end Chance

end LogicalQ.Noise
