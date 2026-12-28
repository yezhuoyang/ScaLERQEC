import LogicalQ.NoiseResults
import ScalerCore.Flows
/-!
# H-for, with the state in it

    { I(t) } round t { I(t + 1) }  for every t          gives          { I(0) } for t ∈ {0..n − 1} { round t } { I(n) }

for programs that measure operators whose values are known at the beginning, with errors between the lines and wrong results.

**The invariant** `I(t)` (`Inv`): the state is the one of the beginning after the errors `S(t)`, all errors before round `t` together, and the results `a[0], …, a[t − 1]`
are written down.  So an operator `P` that had the value `(−1)^v` has now the value `(−1)^(v ⊕ ⟨P, S(t)⟩)`, where `⟨P, S⟩` is 1 if `P` anticommutes with `S`
(`Inv.value`), and a result is this value at its time, flipped if it is wrong (`read`).

`round_triple` is the line for one round, and `for_triple` is the loop.  Nothing here runs a circuit, and `n` is any number.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise.ForRounds
open ScalerCore ScalerCore.Clifford ScalerCore.Clifford.Frame

/-! ## What has to be read -/

/-- The Pauli errors at a place, all together. -/
def mask (n : ℕ) (E : Errors) (gap : Gap) : Frame :=
  { (0 : Frame) with x := fun q => decide (q < n ∧ E (.x gap q) = 1), z := fun q => decide (q < n ∧ E (.z gap q) = 1) }

/-- What the measurements `c` of line `i` say if the errors `f` have happened: the value at the beginning, changed by the errors that anticommute, and
flipped if the result is wrong. -/
def read (known : Product → Bool) (E : Errors) (i : ℕ) (f : Frame) : ℕ → List Op → List Bool
  | _, [] => []
  | k, .measure neg P :: c => (((known P ^^ P.anti f) ^^ neg) ^^ decide (E (.result i k) = 1)) :: read known E i f (k + 1) c
  | k, _ :: c => read known E i f k c

/-- The lines `c` from line `i` on: what the results are and which errors have happened, if `f` have happened before. -/
def course (known : Product → Bool) (n : ℕ) (E : Errors) : ℕ → Frame → List Step → List Bool × Frame
  | _, f, [] => ([], f)
  | i, f, s :: c =>
    let g := f ^^^ mask n E ⟨i, false⟩
    let r := course known n E (i + 1) (g ^^^ mask n E ⟨i, true⟩) c
    (read known E i g 0 s.first ++ r.1, r.2)

/-- `r`, and from number `k` on the results `v`. -/
def written (r : ℕ → Bool) (k : ℕ) (v : List Bool) : ℕ → Bool := fun m => r m ^^ (decide (k ≤ m) && v.getD (m - k) false)

/-- **The invariant**: the state is `ψ` after the errors `f`, and the results are `r`.  (Or this course of events never happens: then `u = 0`.) -/
def Inv (n : ℕ) (ψ : State) (f : Frame) (r : ℕ → Bool) (b : Branch) : Prop := ∃ u, b.state = scale u (f.act n ψ) ∧ (u = 0 ∨ b.recs = r)

/-- The lines `c` with these errors, as in `withErrors`. -/
def lines (n : ℕ) (E : Errors) : ℕ → List Step → List Op
  | _, [] => []
  | i, s :: c => errorsAt E ⟨i, false⟩ n ++ (misread E i 0 s.first ++ (errorsAt E ⟨i, true⟩ n ++ (s.second ++ lines n E (i + 1) c)))

/-- Each operation measures one of the operators `Ps`, on the qubits `0, …, n - 1`, and nothing else happens. -/
def Measures (n : ℕ) (Ps : List Product) (c : List Step) : Prop :=
  ∀ s ∈ c, s.second = [] ∧ ∀ op ∈ s.first, ∃ neg P, op = .measure neg P ∧ P ∈ Ps ∧ ∀ a ∈ P, a.qubit < n

/-- The errors before round `t`. -/
def before (known : Product → Bool) (n : ℕ) (E : Errors) (c : List Step) : ℕ → Frame
  | 0 => 0
  | t + 1 => (course known n E (t * c.length) (before known n E c t) c).2
/-- The results of the rounds `0, …, t - 1`. -/
def results (known : Product → Bool) (n : ℕ) (E : Errors) (c : List Step) : ℕ → List Bool
  | 0 => []
  | t + 1 => results known n E c t ++ (course known n E (t * c.length) (before known n E c t) c).1

/-- The loop: `t` rounds with these errors. -/
def loop (n : ℕ) (E : Errors) (c : List Step) : ℕ → List Op
  | 0 => []
  | t + 1 => loop n E c t ++ lines n E (t * c.length) c

/-! ## One operation -/
variable {n : ℕ} {ψ : State} {f : Frame} {known : Product → Bool} {D : ℕ} {E : Errors}

theorem value_after {P : Product} (hP : ∀ a ∈ P, a.qubit < n) {v : Bool} (h : Stabilized P v ψ) (f : Frame) (u : GInt) :
    P.act (scale u (f.act n ψ)) = scale (sgn (v ^^ P.anti f)) (scale u (f.act n ψ)) := by
  have h : P.act ψ = scale (sgn v) ψ := h
  rw [P.act_scale, Product.act_frame hP, h, Frame.act_scale, scale_scale, scale_scale, scale_scale]
  congr 1
  rw [Bool.xor_comm, sgn_xor]; grind

/-- What the invariant says about an operator with a known value: `(−1)^v` has become `(−1)^(v ⊕ ⟨P, f⟩)`. -/
theorem Inv.value {r : ℕ → Bool} {b : Branch} (h : Inv n ψ f r b) {P : Product} (hP : ∀ a ∈ P, a.qubit < n) {v : Bool} (hv : Stabilized P v ψ) :
    Stabilized P (v ^^ P.anti f) b.state := by
  obtain ⟨u, h, -⟩ := h
  rw [Stabilized, h]; exact value_after hP hv f u

/-- All errors of some operations. -/
def total : List Op → Frame
  | .error P :: c => ofProduct P ^^^ total c
  | _ :: c => total c
  | [] => 0

theorem total_append (a b : List Op) : total (a ++ b) = total a ^^^ total b := by
  induction a with
  | nil => simp [total]
  | cons op a ih => cases op <;> simp only [List.cons_append, total, ih, Frame.xor_assoc]

theorem total_errorsAt (E : Errors) (gap : Gap) (m : ℕ) : total (errorsAt E gap m) = mask m E gap := by
  induction m with
  | zero => simp [errorsAt, total, mask, zero_def]
  | succ m ih =>
    rw [errorsAt_succ, total_append, ih, total_append]
    have x : total (if E (.x gap m) = 1 then [.error [⟨m, true, false⟩]] else []) = keep (decide (E (.x gap m) = 1)) (ofX m) := by
      split_ifs with h <;> simp [total, h, ofProduct, ofFactor]
    have z : total (if E (.z gap m) = 1 then [.error [⟨m, false, true⟩]] else []) = keep (decide (E (.z gap m) = 1)) (ofZ m) := by
      split_ifs with h <;> simp [total, h, ofProduct, ofFactor]
    rw [x, z]
    refine Frame.ext ?_ ?_ ?_ ?_ <;> funext q
    · by_cases h : q = m
      · subst h; simp [mask]
      · have : (q ≤ m) = (q < m) := by simp only [eq_iff_iff]; omega
        simp [mask, h, this]
    · by_cases h : q = m
      · subst h; simp [mask]
      · have : (q ≤ m) = (q < m) := by simp only [eq_iff_iff]; omega
        simp [mask, h, this]
    · simp [mask]
    · simp [mask]

/-- Errors: they come to those that have happened. -/
theorem errors_triple {c : List Op} (hc : ∀ op ∈ c, ∃ P, op = .error P ∧ ∀ a ∈ P, a.qubit < n) : ∀ {p : Pos} {f : Frame} {r : ℕ → Bool} {b : Branch},
    Inv n ψ f r b → ∀ b' ∈ Clifford.branches D c p b, Inv n ψ (f ^^^ total c) r b' := by
  induction c with
  | nil => intro p f r b h b' hb; obtain rfl := List.mem_singleton.1 hb; simpa [total] using h
  | cons op c ih =>
    intro p f r b h b' hb
    simp only [List.mem_cons, forall_eq_or_imp] at hc
    obtain ⟨⟨P, rfl, hP⟩, hc⟩ := hc
    simp only [Clifford.branches, Op.act, List.flatMap_cons, List.flatMap_nil, List.append_nil] at hb
    obtain ⟨u, h1, h2⟩ := h
    obtain ⟨v, -, hv⟩ := Product.act_mul hP f
    have next : Inv n ψ (f ^^^ ofProduct P) r { b with state := P.act b.state } := ⟨u * v, by
      show P.act b.state = _
      rw [h1, P.act_scale, hv, scale_scale], h2.imp (fun z => by rw [z]; grind) id⟩
    have := ih hc next b' hb
    rwa [total, ← Frame.xor_assoc]

theorem gap_triple (gap : Gap) {p : Pos} {r : ℕ → Bool} {b : Branch} (h : Inv n ψ f r b) :
    ∀ b' ∈ Clifford.branches D (errorsAt E gap n) p b, Inv n ψ (f ^^^ mask n E gap) r b' := by
  rw [← total_errorsAt]
  refine errors_triple (fun op hop => ?_) h
  simp only [errorsAt, List.mem_flatMap, List.mem_range, List.mem_append] at hop
  obtain ⟨q, hq, hop | hop⟩ := hop <;> split_ifs at hop <;> simp only [List.mem_singleton, List.not_mem_nil] at hop <;> subst hop
  · exact ⟨_, rfl, by simpa using hq⟩
  · exact ⟨_, rfl, by simpa using hq⟩

/-- A measurement of an operator with a known value: the result is this value, and the state stays. -/
theorem measure_triple {P : Product} (hP : ∀ a ∈ P, a.qubit < n) {v : Bool} (hv : Stabilized P v ψ) {r : ℕ → Bool} {b : Branch} (h : Inv n ψ f r b) (m : ℕ)
    (neg x : Bool) : Inv n ψ f (toggle r m ((v ^^ P.anti f) ^^ neg)) (b.measure m neg P x) := by
  obtain ⟨u, h1, h2⟩ := h
  have state : (b.measure m neg P x).state = scale ((1 + sgn (x ^^ neg) * sgn (v ^^ P.anti f)) * u) (f.act n ψ) := by
    have e := value_after hP hv f u
    rw [← h1] at e
    show P.mix _ b.state = _
    funext s
    have e := congrFun e s
    simp only [Product.mix, e, scale]
    rw [h1]; simp only [scale]; grind
  refine ⟨_, state, ?_⟩
  by_cases e : x = ((v ^^ P.anti f) ^^ neg)
  · rcases h2 with h2 | h2
    · left; rw [h2]; grind
    · right; rw [← h2, ← e]; rfl
  · left
    have : (1 + sgn (x ^^ neg) * sgn (v ^^ P.anti f)) = 0 := by
      revert e; generalize (v ^^ P.anti f) = w; cases x <;> cases w <;> cases neg <;> decide
    rw [this]; grind

theorem toggle_toggle (r : ℕ → Bool) (k : ℕ) (a b : Bool) : toggle (toggle r k a) k b = toggle r k (a ^^ b) := by
  funext j; simp only [toggle, only]; cases decide (j = k) <;> cases a <;> cases b <;> simp

theorem written_nil (r : ℕ → Bool) (k : ℕ) : written r k [] = r := by funext m; simp [written]

theorem written_cons (r : ℕ → Bool) (k : ℕ) (b : Bool) (v : List Bool) : written (toggle r k b) (k + 1) v = written r k (b :: v) := by
  funext m
  simp only [written, toggle, only]
  by_cases e : m = k
  · subst e; simp
  · by_cases h : k + 1 ≤ m
    · obtain ⟨j, rfl⟩ := Nat.exists_eq_add_of_le h
      simp [show k + 1 + j - k = j + 1 by omega, show k ≤ k + 1 + j by omega, show k + 1 + j ≠ k by omega]
    · simp [h, e, show ¬ k ≤ m by omega]

theorem written_append (r : ℕ → Bool) (k : ℕ) (v w : List Bool) : written (written r k v) (k + v.length) w = written r k (v ++ w) := by
  induction v generalizing r k with
  | nil => rw [written_nil]; rfl
  | cons b v ih => rw [← written_cons, List.cons_append, ← written_cons, ← ih, List.length_cons, show k + (v.length + 1) = k + 1 + v.length by omega]

/-- The measurements of a line, some of which are wrong. -/
theorem read_triple {c : List Op} (hc : ∀ op ∈ c, ∃ neg P, op = .measure neg P ∧ Stabilized P (known P) ψ ∧ ∀ a ∈ P, a.qubit < n) (i : ℕ) :
    ∀ {k : ℕ} {p : Pos} {r : ℕ → Bool} {b : Branch}, Inv n ψ f r b →
      (∀ b' ∈ Clifford.branches D (misread E i k c) p b, Inv n ψ f (written r p.recs (read known E i f k c)) b') ∧
      after (misread E i k c) p = { p with recs := p.recs + (read known E i f k c).length } := by
  induction c with
  | nil => intro k p r b h; exact ⟨fun b' hb => by obtain rfl := List.mem_singleton.1 hb; rw [read, written_nil]; exact h, rfl⟩
  | cons op c ih =>
    intro k p r b h
    simp only [List.mem_cons, forall_eq_or_imp] at hc
    obtain ⟨⟨neg, P, rfl, hv, hP⟩, hc⟩ := hc
    set w := (known P ^^ P.anti f) ^^ neg with hw
    set z := decide (E (.result i k) = 1) with hz
    let q := Op.next (.measure neg P) p
    -- the measurement and the flip of its result
    have one : ∀ b₁ ∈ Clifford.branches D (.measure neg P :: if E (.result i k) = 1 then [.flip] else []) p b, Inv n ψ f (toggle r p.recs (w ^^ z)) b₁ := by
      intro b₁ hb₁
      have both : ∀ x, b₁ ∈ Clifford.branches D (if E (.result i k) = 1 then [.flip] else []) q (b.measure p.recs neg P x) → Inv n ψ f (toggle r p.recs (w ^^ z)) b₁ := by
        intro x hx
        have m := measure_triple hP hv h p.recs neg x
        rw [← toggle_toggle]
        split_ifs at hx with e
        · simp only [Clifford.branches, Op.act, List.flatMap_cons, List.flatMap_nil, List.append_nil, List.mem_singleton] at hx
          obtain ⟨u, m1, m2⟩ := m
          subst hx
          refine ⟨u, m1, m2.imp id fun m2 => ?_⟩
          have : z = true := by simp [hz, e]
          show toggle _ (p.recs + 1 - 1) true = _
          rw [m2, this]; rfl
        · obtain rfl := List.mem_singleton.1 hx
          have : z = false := by simp [hz, e]
          have t0 : ∀ g : ℕ → Bool, toggle g p.recs false = g := fun g => by funext j; simp [toggle, only]
          rw [this, t0]; exact m
      simp only [Clifford.branches, Op.act, List.flatMap_cons, List.flatMap_nil, List.append_nil, List.mem_append] at hb₁
      exact hb₁.elim (both _) (both _)
    have pos : after (.measure neg P :: if E (.result i k) = 1 then [.flip] else []) p = q := by split_ifs <;> rfl
    have e : misread E i k (.measure neg P :: c) = (.measure neg P :: if E (.result i k) = 1 then [.flip] else []) ++ misread E i (k + 1) c := rfl
    rw [e]
    refine ⟨fun b' hb => ?_, ?_⟩
    · rw [branches_append, List.mem_flatMap, pos] at hb
      obtain ⟨b₁, hb₁, hb⟩ := hb
      have := (ih hc (k := k + 1) (p := q) (one b₁ hb₁)).1 b' hb
      rw [show q.recs = p.recs + 1 from rfl, written_cons] at this
      exact this
    · rw [after_append, pos, (ih hc (k := k + 1) (p := q) h).2]
      show Pos.mk _ _ = Pos.mk _ _
      rw [read, List.length_cons]; congr 1; show p.recs + 1 + _ = _; omega

/-! ## Lines, and the loop -/
variable {Ps : List Product}

theorem lines_triple (hv : ∀ P ∈ Ps, Stabilized P (known P) ψ) {c : List Step} (hc : Measures n Ps c) : ∀ {i : ℕ} {f : Frame} {p : Pos} {r : ℕ → Bool} {b : Branch},
    Inv n ψ f r b → (∀ b' ∈ Clifford.branches D (lines n E i c) p b, Inv n ψ (course known n E i f c).2 (written r p.recs (course known n E i f c).1) b') ∧
      after (lines n E i c) p = { p with recs := p.recs + (course known n E i f c).1.length } := by
  induction c with
  | nil => intro i f p r b h; exact ⟨fun b' hb => by obtain rfl := List.mem_singleton.1 hb; rw [course, written_nil]; exact h, rfl⟩
  | cons s c ih =>
    intro i f p r b h
    simp only [Measures, List.mem_cons, forall_eq_or_imp] at hc
    obtain ⟨⟨h2, h1⟩, hc⟩ := hc
    have h1 : ∀ op ∈ s.first, ∃ neg P, op = .measure neg P ∧ Stabilized P (known P) ψ ∧ ∀ a ∈ P, a.qubit < n := fun op hop => by
      obtain ⟨neg, P, e, m, hP⟩ := h1 op hop; exact ⟨neg, P, e, hv P m, hP⟩
    set g := f ^^^ mask n E ⟨i, false⟩ with hg
    set g' := g ^^^ mask n E ⟨i, true⟩ with hg'
    have e : lines n E i (s :: c) = errorsAt E ⟨i, false⟩ n ++ (misread E i 0 s.first ++ (errorsAt E ⟨i, true⟩ n ++ lines n E (i + 1) c)) := by
      rw [lines, h2]; rfl
    have a1 : after (misread E i 0 s.first) p = { p with recs := p.recs + (read known E i g 0 s.first).length } := by
      obtain ⟨b₀, h₀⟩ : ∃ b₀, Inv n ψ g (fun _ => false) b₀ := ⟨⟨fun _ => false, fun _ => false, scale 0 (g.act n ψ)⟩, 0, rfl, .inl rfl⟩
      exact (read_triple (D := D) h1 i h₀).2
    have a2 : ∀ {b₀ r₀}, Inv n ψ g' r₀ b₀ → ∀ q : Pos, after (lines n E (i + 1) c) q = _ := fun h₀ q => (ih hc (i := i + 1) (p := q) h₀).2
    rw [e]
    refine ⟨fun b' hb => ?_, ?_⟩
    · rw [branches_append, List.mem_flatMap, after_errorsAt] at hb
      obtain ⟨b₁, hb₁, hb⟩ := hb
      have i1 := gap_triple _ h b₁ hb₁
      rw [branches_append, List.mem_flatMap, a1] at hb
      obtain ⟨b₂, hb₂, hb⟩ := hb
      have i2 := (read_triple h1 i i1).1 b₂ hb₂
      rw [branches_append, List.mem_flatMap, after_errorsAt] at hb
      obtain ⟨b₃, hb₃, hb⟩ := hb
      have i3 := gap_triple _ i2 b₃ hb₃
      have i4 := (ih hc i3).1 b' hb
      rw [written_append] at i4
      exact i4
    · obtain ⟨b₀, h₀⟩ : ∃ b₀, Inv n ψ g' (fun _ => false) b₀ := ⟨⟨fun _ => false, fun _ => false, scale 0 (g'.act n ψ)⟩, 0, rfl, .inl rfl⟩
      rw [after_append, after_errorsAt, after_append, a1, after_append, after_errorsAt, a2 h₀]
      show Pos.mk _ _ = Pos.mk _ _
      rw [course, List.length_append]; congr 1; exact Nat.add_assoc ..

/-- **One round**: `{ I(t) } round t { I(t + 1) }`.  `S(t)` is `before … t`, and the results so far are `results … t`. -/
theorem round_triple (hv : ∀ P ∈ Ps, Stabilized P (known P) ψ) {c : List Step} (hc : Measures n Ps c) (t : ℕ) {p : Pos} {r : ℕ → Bool} {b : Branch}
    (h : Inv n ψ (before known n E c t) (written r p.recs (results known n E c t)) b) :
    ∀ b' ∈ Clifford.branches D (lines n E (t * c.length) c) { p with recs := p.recs + (results known n E c t).length } b,
      Inv n ψ (before known n E c (t + 1)) (written r p.recs (results known n E c (t + 1))) b' := fun b' hb => by
  have := (lines_triple hv hc h).1 b' hb
  rw [written_append] at this
  exact this

/-- **H-for**: `{ I(0) } for t ∈ {0..T − 1} { round t } { I(T) }`, for every number `T` of rounds. -/
theorem for_triple (hv : ∀ P ∈ Ps, Stabilized P (known P) ψ) {c : List Step} (hc : Measures n Ps c) {p : Pos} {r : ℕ → Bool} {b : Branch} (h : Inv n ψ 0 r b) :
    ∀ T, (∀ b' ∈ Clifford.branches D (loop n E c T) p b, Inv n ψ (before known n E c T) (written r p.recs (results known n E c T)) b') ∧
      after (loop n E c T) p = { p with recs := p.recs + (results known n E c T).length } := by
  intro T
  induction T with
  | zero => exact ⟨fun b' hb => by obtain rfl := List.mem_singleton.1 hb; rw [results, written_nil]; exact h, rfl⟩
  | succ T ih =>
    refine ⟨fun b' hb => ?_, ?_⟩
    · rw [loop, branches_append, List.mem_flatMap, ih.2] at hb
      obtain ⟨b₁, hb₁, hb⟩ := hb
      exact round_triple hv hc T (ih.1 b₁ hb₁) b' hb
    · obtain ⟨b₀, h₀⟩ : ∃ b₀, Inv n ψ (before known n E c T) (fun _ => false) b₀ :=
        ⟨⟨fun _ => false, fun _ => false, scale 0 ((before known n E c T).act n ψ)⟩, 0, rfl, .inl rfl⟩
      rw [loop, after_append, ih.2, (lines_triple (D := D) hv hc h₀).2, results, List.length_append]
      show Pos.mk _ _ = Pos.mk _ _
      congr 1; exact Nat.add_assoc ..

/-- The loop is the circuit with errors, up to the errors after the last round. -/
theorem withErrors_loop (c : List Step) (T : ℕ) : withErrors n E 0 (List.replicate T c).flatten = loop n E c T ++ errorsAt E ⟨T * c.length, false⟩ n := by
  have one : ∀ (c : List Step) i, withErrors n E i c = lines n E i c ++ errorsAt E ⟨i + c.length, false⟩ n := fun c => by
    induction c with
    | nil => intro i; rfl
    | cons s c ih => intro i; rw [withErrors, ih, lines, List.length_cons, show i + 1 + c.length = i + (c.length + 1) by omega]; simp only [List.append_assoc]
  have two : ∀ (a b : List Step) i, lines n E i (a ++ b) = lines n E i a ++ lines n E (i + a.length) b := fun a => by
    induction a with
    | nil => intro b i; rfl
    | cons s a ih =>
      intro b i
      rw [List.cons_append, lines, ih, lines, List.length_cons, show i + 1 + a.length = i + (a.length + 1) by omega]; simp only [List.append_assoc]
  have three : lines n E 0 (List.replicate T c).flatten = loop n E c T := by
    induction T with
    | zero => rfl
    | succ T ih =>
      rw [List.replicate_succ', List.flatten_append, two, ih, loop, Nat.zero_add]
      simp [List.length_flatten]
  rw [one, three]; simp [List.length_flatten]

/-! ## Rounds of measurements, with errors only before each round -/

/-- One round: a mark, at which errors can happen, and then the operators `Ps` are measured. -/
def round (Ps : List Product) : List Step := [{}, ⟨Ps.map (.measure false), []⟩]

/-- `T[t]`: the errors just before round `t`. -/
def errors (n : ℕ) (E : Errors) (t : ℕ) : Frame := mask n E ⟨2 * t + 1, false⟩

/-- Errors on qubits are only at the marks. -/
def AtMarks (E : Errors) : Prop := ∀ gap q, gap.inside = true ∨ gap.line % 2 = 0 → E (.x gap q) = 0 ∧ E (.z gap q) = 0

theorem mask_none (h : AtMarks E) {gap : Gap} (hg : gap.inside = true ∨ gap.line % 2 = 0) : mask n E gap = 0 := by
  refine Frame.ext ?_ ?_ rfl rfl <;> funext q <;> simp [mask, h gap q hg]

/-- **What a round does to the invariant**: `S(t + 1) = S(t) ⊕ T[t]`, and the new results are `⟨P, S(t + 1)⟩`, for each `P`, flipped if they are wrong. -/
theorem round_step (h : AtMarks E) (Ps : List Product) (t : ℕ) :
    before known n E (round Ps) (t + 1) = before known n E (round Ps) t ^^^ errors n E t ∧
    results known n E (round Ps) (t + 1) = results known n E (round Ps) t ++
      read known E (2 * t + 1) (before known n E (round Ps) (t + 1)) 0 (Ps.map (.measure false)) := by
  have e : t * (round Ps).length = 2 * t := by simp [round, Nat.mul_comm]
  have m1 : mask n E ⟨2 * t, false⟩ = 0 := mask_none h (.inr (by simp))
  have m2 : mask n E ⟨2 * t, true⟩ = 0 := mask_none h (.inl rfl)
  have m3 : mask n E ⟨2 * t + 1, true⟩ = 0 := mask_none h (.inl rfl)
  have one : before known n E (round Ps) (t + 1) = before known n E (round Ps) t ^^^ errors n E t := by
    rw [before, e, round, course, course, course, m1, m2, m3]; simp [errors]
  refine ⟨one, ?_⟩
  rw [one, results, e]
  congr 1
  rw [round, course, course, course, m1, m2]; simp [read, errors]

theorem round_measures {Ps : List Product} (h : ∀ P ∈ Ps, ∀ a ∈ P, a.qubit < n) : Measures n Ps (round Ps) := by
  intro s hs
  simp only [round, List.mem_cons, List.not_mem_nil, or_false] at hs
  rcases hs with rfl | rfl
  · exact ⟨rfl, by simp⟩
  · refine ⟨rfl, fun op hop => ?_⟩
    obtain ⟨P, hP, rfl⟩ := List.mem_map.1 hop
    exact ⟨false, P, rfl, hP, h P hP⟩
end LogicalQ.Noise.ForRounds
