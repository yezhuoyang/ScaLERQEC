import LerProof.SourceFrames
import LerProof.Fixed
/-!
# The circuit in the file and its reduction have the same probabilities

`Source.born`: if the kernel finds, with one pass through the reduction, that detectors and observables have fixed values without noise, then every
event has the probability in the reduction that Born's rule gives for the circuit with all its gates and signs.
-/
namespace LerProof.Born
open ScalerCore.Clifford (Product Pos Frame run step after ideal IsIdeal finalGroup zErrors zeros mean)
open ScalerCore.Clifford.Frame (ofZ ofProduct keep)

/-! ## The instructions as steps -/

theorem lineSteps_ideal (l : Line) : IsIdeal l.steps := by
  cases l <;> simp [IsIdeal, Line.steps, ScalerCore.Clifford.Op.isFault]

theorem lineSteps_after (l : Line) (p : Pos) : after l.steps p = { p with recs := l.results p.recs } := by cases l <;> rfl

theorem steps_ideal_all (lines : List Line) : IsIdeal (lines.flatMap Line.steps) := by
  intro s hs
  obtain ⟨l, -, hs⟩ := List.mem_flatMap.1 hs
  exact lineSteps_ideal l s hs

theorem steps_after_dets (lines : List Line) (p : Pos) : (after (lines.flatMap Line.steps) p).dets = p.dets := by
  induction lines generalizing p with
  | nil => rfl
  | cons l lines ih => rw [List.flatMap_cons, after_append, lineSteps_after, ih]

/-- All instructions move every difference as their reductions do. -/
theorem lines_same {n : Nat} {lines : List Line} (h : ∀ l ∈ lines, l.Fits n) {p : Pos} {s : PauliFrame} {f : Frame} {m : Nat → Bool} (same : Same s f m) :
    Same (spreads (reduceAll lines p.recs) s) (run 0 (lines.flatMap Line.steps) p f) m := by
  induction lines generalizing p s f with
  | nil => exact same
  | cons l lines ih =>
    rw [List.flatMap_cons, reduceAll, spreads_append, ScalerCore.Clifford.run_append, lineSteps_after]
    exact ih (fun l hl => h l (List.mem_cons_of_mem _ hl)) (p := { p with recs := l.results p.recs }) (line_same (h l List.mem_cons_self) same)

/-! ## The sum over all faults -/

theorem lineProbability_eq {n den : Nat} {A B : (Nat → Bool) → Bool} {ideal_ : List Step}
    (known : ∀ m, mean n ideal_ (zeros n) (fun s _ => if A fun i => s i ^^ m i then 1 else 0) = if B m then 1 else 0)
    {lines : List Line} : ∀ {done : List Step} {s : PauliFrame} {m : Nat → Bool}, (∀ op ∈ done, op.physical n) → (after done).dets = 0 →
      (∀ l ∈ lines, l.Fits n) → ideal done ++ lines.flatMap Line.steps = ideal_ → Same s (run 0 done {} 0) m →
      lineProbability n den A lines done m = outcome den (fun s => if B s.m then 1 else 0) (reduceAll lines (after done).recs) s := by
  induction lines with
  | nil =>
    intro done s m hp hd _ hi same
    rw [List.flatMap_nil, List.append_nil] at hi
    rw [lineProbability, reduceAll, outcome, ScalerCore.Clifford.mean_faults hp, hi, ← known, same.m]
    simp only [ScalerCore.Clifford.faults, hd, Bool.xor_assoc]
  | cons l lines ih =>
    intro done s m hp hd hf hi same
    have hl := hf l List.mem_cons_self
    have rest := fun l' hl' => hf l' (List.mem_cons_of_mem _ hl')
    have hw : after (done ++ l.steps) = { after done with recs := l.results (after done).recs } := by rw [after_append, lineSteps_after]
    have ph : ∀ op ∈ done ++ l.steps, op.physical n := fun op h' => (List.mem_append.1 h').elim (hp op) (hl.1 op)
    have hi' : ideal (done ++ l.steps) ++ lines.flatMap Line.steps = ideal_ := by
      rw [ideal_append, ScalerCore.Clifford.ideal_eq (lineSteps_ideal l), List.append_assoc]; exact hi
    have moved : Same (spreads (l.reduce (after done).recs) s) (run 0 (done ++ l.steps) {} 0) m := by
      rw [ScalerCore.Clifford.run_append]; exact line_same hl same
    rw [lineProbability, reduceAll, line_outcome hl]
    have start := ih (done := done ++ l.steps) ph (by rw [hw]; exact hd) rest hi' moved
    rw [hw] at start
    refine meanOf_eq start (fun a ha => ?_) 1
    -- the faults are on the qubits of the circuit
    have hq : (∀ q ∈ a.x, q < n) ∧ ∀ q ∈ a.z, q < n := by
      have record : ∀ {r p}, a ∈ wrongly r p → (∀ q ∈ a.x, q < n) ∧ ∀ q ∈ a.z, q < n := fun {r p} ha => by
        unfold wrongly at ha
        split at ha
        · cases ha
        · rw [List.mem_singleton] at ha; subst ha; simp
      cases l with
      | measure neg P w => exact record ha
      | measureReset neg b w => exact record ha
      | pad v w => exact record ha
      | noise faults => exact hl.2 a ha
      | _ => cases ha
    have phys := fault_physical hq
    have hw' : after (done ++ l.steps ++ a.steps) = after (done ++ l.steps) := by rw [after_append, after_faults (fault_steps a)]
    have one := ih (done := done ++ l.steps ++ a.steps) (s := (spreads (l.reduce (after done).recs) s).hit a) (m := invert m a.m)
      (fun op h' => (List.mem_append.1 h').elim (ph op) (phys op)) (by rw [hw', hw]; exact hd) rest
      (by rw [ideal_append, ideal_faults (fault_steps a), List.append_nil]; exact hi')
      (by rw [ScalerCore.Clifford.run_append]; exact hit_steps moved a _)
    rw [hw', hw] at one
    exact one

/-! ## What is fixed without noise -/

/-- The operator `Z` of a qubit. -/
def zAt (q : Nat) : PauliFrame := ⟨fun _ => false, fun i => decide (i = q), fun _ => false⟩

theorem zAt_same (q : Nat) : Same (zAt q) (ofZ q) fun _ => false :=
  ⟨by funext i; simp [zAt], by funext i; simp [zAt], by funext i; simp [zAt]⟩

/-- The operations change none of the parities. -/
def Quiet (sets : List (List Nat)) (ops : List Op) (s : PauliFrame) : Prop := ∀ l ∈ sets, odd (spreads ops s).m l = false

/-- Nobody sees the `Z` behind a measurement or a reset. -/
def Blind (sets : List (List Nat)) : List Op → Prop
  | [] => True
  | op :: ops => (∀ q, op = .R q ∨ (∃ i, op = .M q i) → Quiet sets ops (zAt q)) ∧ Blind sets ops

theorem quiet_same {n : Nat} {ops : List Op} {p : Pos} {s : PauliFrame} {f : Frame} {m : Nat → Bool} (fits : Fits n ops p.recs) (same : Same s f m) :
    Same (spreads ops s) (run 0 (quiet ops p.recs) p f) m := by
  induction ops generalizing p s f with
  | nil => exact same
  | cons op ops ih =>
    rw [run_cons fits.1]
    exact ih (p := op.next p) fits.2 (spread_steps fits.1 same)

theorem silent_of_same {sets : List (List Nat)} {s : PauliFrame} {f : Frame} (same : Same s f fun _ => false) : Silent sets f ↔ ∀ l ∈ sets, odd s.m l = false := by
  rw [Silent, same.m]
  simp only [Bool.xor_false]

theorem blind_of_unseen {n : Nat} {sets : List (List Nat)} {ops : List Op} {p : Pos} (fits : Fits n ops p.recs) (h : Unseen sets ops p) : Blind sets ops := by
  induction ops generalizing p with
  | nil => trivial
  | cons op ops ih =>
    exact ⟨fun q hq => (silent_of_same (quiet_same (p := op.next p) fits.2 (zAt_same q))).1 (h.1 q hq), ih (p := op.next p) fits.2 h.2⟩

theorem Blind.right {sets : List (List Nat)} {ops ops' : List Op} (h : Blind sets (ops ++ ops')) : Blind sets ops' := by
  induction ops with
  | nil => exact h
  | cons op ops ih => exact ih h.2

/-- Nobody sees the operators that the measurements and resets among the steps leave free. -/
def StepsBlind (sets : List (List Nat)) : List Step → Pos → Prop
  | [], _ => True
  | op :: c, p => Silent sets (run 0 c (op.next p) (ofProduct op.gauge)) ∧ StepsBlind sets c (op.next p)

theorem spreads_none {ops : List Op} : spreads ops .none = .none := by
  induction ops with
  | nil => rfl
  | cons op ops ih =>
    have : op.spread .none = .none := by
      cases op <;> simp [Op.spread, PauliFrame.none]
    show spreads ops (op.spread .none) = _
    rw [this, ih]

/-- Behind a measurement of a product, the `Z` of the last qubit leaves as the product. -/
theorem free_product {Q : Product} {last : ScalerCore.Clifford.Factor} (h : Proper (Q ++ [last])) :
    Same (spreads (leave Q last) (zAt last.qubit)) (ofProduct (Q ++ [last])) fun _ => false := by
  have there := leave_enter h .none true fun _ => false
  rw [spreads_none] at there
  have e : zAt last.qubit = ⟨PauliFrame.none.x, fun i => if i = last.qubit then PauliFrame.none.z i ^^ true else PauliFrame.none.z i, fun _ => false⟩ := by
    simp only [zAt, PauliFrame.none, PauliFrame.mk.injEq, and_true, true_and]
    funext i; by_cases e : i = last.qubit <;> simp [e]
  rw [e, there]
  exact ⟨by funext i; simp [PauliFrame.none], by funext i; simp [PauliFrame.none], by funext i; simp⟩

/-- Behind a reset, its own operator is free. -/
theorem after_reset {sets : List (List Nat)} {a : ScalerCore.Clifford.Factor} (ok : a.x = true ∨ a.z = true) {ops : List Op} {X : Frame → Prop}
    (free : ∀ {s : PauliFrame} {f : Frame}, Same s f (fun _ => false) → Quiet sets ops s → X f)
    (q : Quiet sets (turn a ++ noiseOf [] ++ [] ++ ops) (zAt a.qubit)) : X (ofProduct [a]) := by
  have one : Proper ([] ++ [a]) := ⟨by simp, by simpa using ok⟩
  have same := free_product one
  rw [show leave [] a = turn a by simp [leave]] at same
  refine free same ?_
  simpa only [Quiet, spreads_append, spreads_noise, List.append_nil] using q

theorem blind_lines {n : Nat} {sets : List (List Nat)} {lines : List Line} (h : ∀ l ∈ lines, l.Fits n) {p : Pos}
    (blind : Blind sets (reduceAll lines p.recs)) : StepsBlind sets (lines.flatMap Line.steps) p := by
  induction lines generalizing p with
  | nil => trivial
  | cons l lines ih =>
    have hl := h l List.mem_cons_self
    have rest := fun l' hl' => h l' (List.mem_cons_of_mem _ hl')
    rw [reduceAll] at blind
    have later := ih rest (p := { p with recs := l.results p.recs }) blind.right
    -- what one free operator does
    have free : ∀ {s : PauliFrame} {f : Frame}, Same s f (fun _ => false) → Quiet sets (reduceAll lines (l.results p.recs)) s →
        Silent sets (run 0 (lines.flatMap Line.steps) { p with recs := l.results p.recs } f) := fun same q =>
      (silent_of_same (lines_same rest (p := { p with recs := l.results p.recs }) same)).2 q
    have nothing : ∀ p', Silent sets (run 0 (lines.flatMap Line.steps) p' (ofProduct [])) := fun p' => by
      rw [show ofProduct [] = 0 from rfl, ScalerCore.Clifford.run_zero 0 (steps_ideal_all lines)]; exact Silent.zero sets
    cases l with
    | gate1 g q => exact ⟨nothing _, later⟩
    | gate2 g a b => exact ⟨nothing _, later⟩
    | spp dag P => exact ⟨nothing _, later⟩
    | pad v w => exact ⟨nothing _, later⟩
    | noise faults => exact later
    | reset a =>
      have q : Quiet sets (turn a ++ noiseOf [] ++ [] ++ reduceAll lines p.recs) (zAt a.qubit) := blind.1 a.qubit (.inl rfl)
      exact ⟨after_reset (by simpa using (hl.1 _ (List.mem_singleton.2 rfl)).1) free q, later⟩
    | measure neg P w =>
      obtain ⟨Q, last, rfl⟩ := last_of hl.2.1
      have e : (Line.measure neg (Q ++ [last]) w).reduce p.recs ++ reduceAll lines (p.recs + 1) =
          enter Q last ++ (.M last.qubit p.recs :: (noiseOf (wrongly p.recs w) ++ leave Q last ++ reduceAll lines (p.recs + 1))) := by
        simp [Line.reduce, Line.before, Line.behind, Line.faults, toLast_eq, fromLast_eq]
      have b : Blind sets (.M last.qubit p.recs :: (noiseOf (wrongly p.recs w) ++ leave Q last ++ reduceAll lines (p.recs + 1))) :=
        Blind.right (ops := enter Q last) (by rw [← e]; exact blind)
      have q := b.1 last.qubit (.inr ⟨_, rfl⟩)
      refine ⟨free (free_product hl.2.2) ?_, later⟩
      simpa only [Quiet, spreads_append, spreads_noise, Line.results] using q
    | measureReset neg a w =>
      have e : (Line.measureReset neg a w).reduce p.recs ++ reduceAll lines (p.recs + 1) =
          (turn a ++ [.M a.qubit p.recs] ++ noiseOf (wrongly p.recs w)) ++ (.R a.qubit :: (turn a ++ noiseOf [] ++ [] ++ reduceAll lines (p.recs + 1))) := by
        simp [Line.reduce, Line.before, Line.behind, Line.faults, noiseOf]
      have b : Blind sets (.R a.qubit :: (turn a ++ noiseOf [] ++ [] ++ reduceAll lines (p.recs + 1))) :=
        Blind.right (ops := turn a ++ [.M a.qubit p.recs] ++ noiseOf (wrongly p.recs w)) (by rw [← e]; exact blind)
      have q := b.1 a.qubit (.inl rfl)
      refine ⟨?_, after_reset hl.2 free q, later⟩
      -- the reset takes away what the measurement has left free
      have gone : step 0 (.reset a) { p with recs := p.recs + 1 } (ofProduct [a]) = 0 := by
        apply Frame.ext <;> funext i <;> by_cases e : i = a.qubit <;>
          simp [step, ScalerCore.Clifford.put, ofProduct, ScalerCore.Clifford.Frame.ofFactor, e]
      show Silent sets (run 0 (lines.flatMap Line.steps) _ (step 0 (.reset a) { p with recs := p.recs + 1 } (ofProduct [a])))
      rw [gone, ScalerCore.Clifford.run_zero 0 (steps_ideal_all lines)]; exact Silent.zero sets

theorem steps_silent {sets : List (List Nat)} {c : List Step} (h : IsIdeal c) {p : Pos} {T : Frame → Prop} (blind : StepsBlind sets c p)
    (hT : ∀ f, T f → Silent sets (run 0 c p f)) : ∀ f, finalGroup 0 c p T f → Silent sets f := by
  induction c generalizing p T with
  | nil => exact hT
  | cons op c ih =>
    have hc : IsIdeal c := fun s hs => h s (List.mem_cons_of_mem _ hs)
    refine ih hc blind.2 ?_
    rintro _ ⟨g, hg, e, rfl⟩
    rw [ScalerCore.Clifford.run_xor 0 hc, ScalerCore.Clifford.run_keep 0 hc]
    exact (hT g hg).xor (blind.1.keep e)

/-! ## The theorem -/

theorem source_physical {n : Nat} {lines : List Line} (h : ∀ l ∈ lines, l.Fits n) : ∀ s ∈ lines.flatMap Line.steps, s.physical n := fun s hs => by
  obtain ⟨l, hl, hs⟩ := List.mem_flatMap.1 hs
  exact (h l hl).1 s hs

/-- What the pass over the reduction says. -/
theorem blind_of_ok {C : Circuit} {n : Nat} (h : C.fixedOk n = true) :
    Fits n C.ops 0 ∧ Blind (C.detectors ++ C.observables) C.ops ∧ ∀ q, Quiet (C.detectors ++ C.observables) C.ops (zAt q) := by
  obtain ⟨h₁, h⟩ := both.1 h
  have fits := fits_of_ok h₁
  obtain ⟨X, Z, sees, unseen, h⟩ := pass_sound (Nat.le_refl _) (p := {}) fits h
  refine ⟨fits, blind_of_unseen (p := {}) fits unseen, fun q => (silent_of_same (quiet_same (p := {}) fits (zAt_same q))).1 (flipped_silent ?_)⟩
  have := sees.z q
  rw [show Z = 0 from Nat.eq_of_beq_eq_true h, lane_zero] at this
  exact this.symm

/-- **Each event has the probability of quantum mechanics.** `S` is the circuit with all its gates and signs. The numbers in the theorems about its
reduction are the probabilities that Born's rule gives for `S`, compared with any run without noise. -/
theorem _root_.LerProof.Source.born {S : Source} {n : Nat} (fits : ∀ l ∈ S.lines, l.Fits n) (h : S.reduce.fixedOk n = true) :
    (∃ o, S.Possible n o) ∧ ∀ o, S.Possible n o → ∀ E, S.quantum n o E = S.reduce.expect fun d x => if E d x then 1 else 0 := by
  obtain ⟨-, blind, start⟩ := blind_of_ok h
  have ideal_ : IsIdeal S.steps := steps_ideal_all S.lines
  have phys := source_physical fits
  have dets : (after S.steps).dets = 0 := steps_after_dets S.lines {}
  have total := ScalerCore.Clifford.total_ne_zero 0 phys (fun _ => false) fun _ => false
  constructor
  · refine Classical.byContradiction fun no => total ?_
    have all : ∀ b ∈ ScalerCore.Clifford.branches 0 S.steps {} ⟨fun _ => false, fun _ => false, zeros n⟩,
        ScalerCore.Clifford.norm n b.state = 0 := fun b hb => Classical.byContradiction fun hn => no ⟨_, b, hb, rfl, hn⟩
    exact (weight_known (φ := fun _ _ => 1) (v := 0) fun b hb hn => absurd (all b hb) hn).trans (Int.zero_mul _)
  · intro o possible E
    have silent := steps_silent (sets := S.detectors ++ S.observables) (T := zErrors n) ideal_ (blind_lines fits (p := {}) blind)
      (silent_zErrors ideal_ fun q _ => (silent_of_same (lines_same fits (p := {}) (zAt_same q))).2 (start q))
    -- all possible runs give the same detectors
    have fixed : ∀ o', S.Possible n o' → ∀ l ∈ S.detectors ++ S.observables, odd o' l = odd o l := by
      rintro _ ⟨b', hb', rfl, h'⟩ l hl
      obtain ⟨b, hb, rfl, h⟩ := possible
      obtain ⟨f, hf, hs⟩ := ScalerCore.Clifford.known_all 0 ideal_ phys {} (ScalerCore.Clifford.known_start n _ rfl) hb' hb h' h
      rw [hs.recs, odd_xor, silent f hf l hl, Bool.xor_false]
    refine (lineProbability_eq (ideal_ := S.steps) (B := fun m => E (parities m S.detectors) (parities m S.observables)) ?_ (lines := S.lines)
      (done := []) (s := .none) (by simp) rfl fits rfl ⟨rfl, rfl, rfl⟩).trans rfl
    intro m
    simp only [mean, dets]
    rw [weight_known (v := if E (parities m S.detectors) (parities m S.observables) then 1 else 0)]
    · have total : (ScalerCore.Clifford.weight n (fun _ _ => 1) (ScalerCore.Clifford.branches 0 S.steps {}
        ⟨fun _ => false, fun _ => false, zeros n⟩) : Rat) ≠ 0 := by exact_mod_cast total
      split <;> simp [Rat.div_def, Rat.mul_inv_cancel _ total]
    · intro b hb h
      have same : ∀ l ∈ S.detectors ++ S.observables, odd (fun i => (b.recs i ^^ m i) ^^ o i) l = odd m l := by
        intro l hl
        rw [odd_xor, odd_xor, fixed _ ⟨b, hb, rfl, h⟩ l hl]
        cases odd o l <;> cases odd m l <;> rfl
      rw [parities_congr fun l hl => same l (List.mem_append_left _ hl), parities_congr fun l hl => same l (List.mem_append_right _ hl)]

end LerProof.Born
