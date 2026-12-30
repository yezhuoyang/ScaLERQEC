import ScalerCore.FrameBack

/-!
# Certificates: checking the C++ fault compiler, circuit by circuit

The C++ compiler finds what every fault does with a fast, unverified backward pass. A *certificate* is a
circuit together with everything that the compiler claims about it. `check` compares the claims with the
backward pass of `ScalerCore/FrameBack.lean`; theorem `check_sound` says that if it accepts, then all
claims are true in the frame simulation. So for a checked circuit the backward pass of the compiler need
not be trusted. The fault table that is made of these sets is not part of the certificate.
What the sets mean for the samplers is theorem `sampler_law` in `ScalerCore/FrameSampler.lean`.
`ScalerCore/CertificateParse.lean` describes the text format, `verified/tools/certify.py` writes it.
-/

namespace ScalerCore.Clifford

/-- A line of a certificate: an operation of the circuit, or a claim. Sets of outputs are increasing lists. -/
inductive Line
  | op (o : Op)
  /-- At this point of the circuit, an X error on qubit `q` flips the outputs `x`, and a Z error the outputs `z`. -/
  | site (q : Nat) (x z : List Nat)
  /-- If the result recorded last is wrong, the outputs `s` flip. -/
  | result (s : List Nat)
  /-- `s` is one of the gauge sets: the outputs flipped by a Pauli operator that stabilizes the state, because the
  state has just been prepared or measured. These outputs are random without any noise. -/
  | coin (s : List Nat)

abbrev Certificate := List Line

/-- The circuit of a certificate. -/
def circuitOf (c : Certificate) : List Op := c.filterMap fun | .op o => some o | _ => none

/-! ### Sets as increasing lists and as bit masks -/

def increasing : List Nat → Bool
  | a :: b :: l => a < b && increasing (b :: l)
  | _ => true

def mask (s : List Nat) : Nat := s.foldr (fun i v => 1 <<< i ||| v) 0

/-- Whether the list `s` is the increasing list of the elements of the mask `v`. -/
def denotes (s : List Nat) (v : Nat) : Bool := increasing s && mask s == v

/-- Sort, and drop repetitions. -/
def normalize (l : List Nat) : List Nat :=
  (l.mergeSort).foldr (fun a r => if r.head? = some a then r else a :: r) []

/-! ### The checker -/

/-- Every operation is well formed at its position. -/
def wellFormed : List Op → Pos → Bool
  | [], _ => true
  | op :: c, p => op.wellFormed p && !op.isFault && wellFormed c (op.next p)

/-- What the walk from the end of a certificate to its start knows. -/
structure Walk where
  /-- The position that has been reached. -/
  pos : Pos
  sens : Sens := {}
  /-- The gauge sets that have been met. -/
  gauges : List Nat := []
  /-- The gauge sets that have been claimed. -/
  coins : List Nat := []
  /-- The number of lines behind this point. -/
  behind : Nat := 0
  /-- The first line, in the order of the file, that is wrong: how many lines are behind it, and what is wrong. -/
  error : Option (Nat × String) := none

def Op.prev : Op → Pos → Pos
  | .measure _ _, p | .pad _, p => { p with recs := p.recs - 1 }
  | .detector _, p => { p with dets := p.dets - 1 }
  | _, p => p

/-- The product that stabilizes the state right after an operation, because of this operation. -/
def Op.gauge : Op → Product
  | .measure _ P => P
  | .reset a => [a]
  | _ => []

def elements (v : Nat) : List Nat := (List.range (v.log2 + 1)).filter v.testBit

def complain (what : String) (claimed : List Nat) (v : Nat) : String :=
  s!"{what} flips the outputs {elements v}, but the claim is {claimed}"

/-- Go back over one line. `D` is the number of detectors of the circuit. -/
def visit (D : Nat) (l : Line) (w : Walk) : Walk :=
  let w := { w with behind := w.behind + 1 }
  match l with
  | .op o =>
    let p := o.prev w.pos
    let g := w.sens.of o.gauge
    { w with pos := p, sens := back D o p w.sens, gauges := if g = 0 then w.gauges else g :: w.gauges }
  | .site q x z =>
    let vx := w.sens.x.get q
    let vz := w.sens.z.get q
    if denotes x vx then
      if denotes z vz then w
      else { w with error := some (w.behind, complain s!"a Z error on qubit {q}" z vz) }
    else { w with error := some (w.behind, complain s!"an X error on qubit {q}" x vx) }
  | .result s =>
    let v := w.sens.recs.get (w.pos.recs - 1)
    if w.pos.recs = 0 then { w with error := some (w.behind, "there is no result yet") }
    else if denotes s v then w
    else { w with error := some (w.behind, complain "the result recorded last" s v) }
  | .coin s =>
    if increasing s then { w with coins := mask s :: w.coins }
    else { w with error := some (w.behind, "a set must be increasing") }

/-- `none` if the circuit is well formed and all claims are right; otherwise the number of a wrong line, counted from 1
(or 0 for the certificate as a whole), and what is wrong with it. -/
def check (c : Certificate) : Option (Nat × String) :=
  let ops := circuitOf c
  if wellFormed ops {} then
    let last := after ops
    let w := c.foldr (visit last.dets) { pos := last }
    match w.error with
    | some (behind, what) => some (c.length + 1 - behind, what)
    | none =>
      -- the start of the circuit is a reset of all qubits: Z is a stabilizer there
      let gauges := normalize (w.gauges ++ w.sens.z.data.toList.filter (· ≠ 0))
      if gauges = w.coins.mergeSort then none
      else some (0, s!"the coins are wrong: there are {gauges.length} gauge sets, and {w.coins.length} are claimed")
  else some (0, "the circuit is not well formed")

/-! ### What a correct certificate says -/

/-- The outputs that the faults in a circuit flip: first the detectors, then the observables. -/
def outputs (c : List Op) : Nat → Bool := flips (after c).dets c

/-- `s` is the increasing list of the outputs that the faults in `c` flip. -/
def Flips (c : List Op) (s : List Nat) : Prop := increasing s = true ∧ ∀ i, i ∈ s ↔ outputs c i = true

/-- `P` stabilizes the state between the two parts `c₁` and `c₂` of the circuit `c`, for one of the reasons that a frame
simulator goes by: every qubit starts in the state `|0⟩`, and an operation has just reset a qubit or measured `P`. -/
inductive Gauge (c : List Op) : List Op → Product → List Op → Prop
  | start (q : Nat) : Gauge c [] [⟨q, false, true⟩] c
  | behind (c₁ : List Op) (op : Op) (c₂ : List Op) (h : c = c₁ ++ op :: c₂) : Gauge c (c₁ ++ [op]) op.gauge c₂

/-- All claims of a certificate are true in the frame simulation. -/
structure Certificate.Correct (c : Certificate) : Prop where
  wellFormed : wellFormed (circuitOf c) {} = true
  site : ∀ l₁ q x z l₂, c = l₁ ++ .site q x z :: l₂ →
    Flips (circuitOf l₁ ++ .error [⟨q, true, false⟩] :: circuitOf l₂) x ∧
    Flips (circuitOf l₁ ++ .error [⟨q, false, true⟩] :: circuitOf l₂) z
  result : ∀ l₁ s l₂, c = l₁ ++ .result s :: l₂ →
    0 < (after (circuitOf l₁)).recs ∧ Flips (circuitOf l₁ ++ .flip :: circuitOf l₂) s
  coin : ∀ s, .coin s ∈ c → s ≠ [] ∧ ∃ c₁ P c₂, Gauge (circuitOf c) c₁ P c₂ ∧ Flips (c₁ ++ .error P :: c₂) s
  coins : ∀ c₁ P c₂, Gauge (circuitOf c) c₁ P c₂ → Flips (c₁ ++ .error P :: c₂) [] ∨
    ∃ s, .coin s ∈ c ∧ Flips (c₁ ++ .error P :: c₂) s

/-! ### Soundness of the checker -/

theorem testBit_mask (s : List Nat) (i : Nat) : (mask s).testBit i = true ↔ i ∈ s := by
  induction s with
  | nil => simp [mask]
  | cons a s ih =>
    simp only [mask, List.foldr_cons] at ih ⊢
    simp only [Nat.testBit_or, testBit_bit, Bool.or_eq_true, decide_eq_true_eq, ih, List.mem_cons]

theorem denotes_iff {s : List Nat} {v : Nat} :
    denotes s v = true ↔ increasing s = true ∧ ∀ i, i ∈ s ↔ v.testBit i = true := by
  simp only [denotes, Bool.and_eq_true, beq_iff_eq]
  refine and_congr_right fun _ => ⟨fun h i => by rw [← h, testBit_mask], fun h => Nat.eq_of_testBit_eq fun i => ?_⟩
  exact Bool.eq_iff_iff.2 ((testBit_mask s i).trans (h i))

theorem mem_normalize (l : List Nat) (v : Nat) : v ∈ normalize l ↔ v ∈ l := by
  rw [normalize, ← List.mem_mergeSort (l := l) (le := fun a b => decide (a ≤ b))]
  generalize l.mergeSort = l
  induction l generalizing v with
  | nil => simp
  | cons a l ih =>
    simp only [List.foldr_cons, List.mem_cons]
    split
    · rename_i h
      have := (ih a).1 (List.mem_of_mem_head? h)
      rw [ih]
      constructor
      · exact .inr
      · rintro (rfl | h) <;> assumption
    · rw [List.mem_cons, ih]

theorem prev_next (op : Op) (p : Pos) : op.prev (op.next p) = p := by cases op <;> simp [Op.prev, Op.next]

theorem wellFormed_ideal {c : List Op} {p : Pos} (h : wellFormed c p = true) : IsIdeal c ∧ Paired c := by
  induction c generalizing p with
  | nil => simp [IsIdeal, Paired]
  | cons op c ih =>
    simp only [Clifford.wellFormed, Bool.and_eq_true, Bool.not_eq_true'] at h
    obtain ⟨hi, hp⟩ := ih h.2
    refine ⟨by simpa [IsIdeal, h.1.2] using hi, fun g a b hm => ?_⟩
    rcases List.mem_cons.1 hm with rfl | hm
    · have := h.1.1
      simp only [Op.wellFormed, Bool.and_eq_true, bne_iff_ne] at this
      exact this.2
    · exact hp g a b hm

/-- The gauge sets of the circuit `c`, except those of its start. -/
def gaugesOf (D : Nat) : List Op → Pos → List Nat
  | [], _ => []
  | op :: c, p =>
    let g := (sens D c (op.next p)).of op.gauge
    if g = 0 then gaugesOf D c (op.next p) else g :: gaugesOf D c (op.next p)

/-- What the walk knows when it has reached position `p`, with the lines `l` behind it. -/
theorem walk_eq (D : Nat) (l : Certificate) (p : Pos) :
    let w := l.foldr (visit D) { pos := after (circuitOf l) p }
    w.pos = p ∧ w.sens = sens D (circuitOf l) p ∧ w.gauges = gaugesOf D (circuitOf l) p := by
  induction l generalizing p with
  | nil => exact ⟨rfl, rfl, rfl⟩
  | cons a l ih =>
    cases a with
    | op o =>
      obtain ⟨h₁, h₂, h₃⟩ := ih (o.next p)
      simp only [circuitOf, List.filterMap_cons, after, List.foldl_cons, List.foldr_cons] at h₁ h₂ h₃ ⊢
      simp only [visit, h₁, h₂, h₃, prev_next, sens, gaugesOf]
      exact ⟨trivial, trivial, trivial⟩
    | site q x z =>
      have := ih p
      simp only [circuitOf, List.filterMap_cons, List.foldr_cons, visit] at this ⊢
      split <;> (try split) <;> exact this
    | result s =>
      have := ih p
      simp only [circuitOf, List.filterMap_cons, List.foldr_cons, visit] at this ⊢
      split <;> (try split) <;> exact this
    | coin s =>
      have := ih p
      simp only [circuitOf, List.filterMap_cons, List.foldr_cons, visit] at this ⊢
      split <;> exact this

theorem visit_error {D : Nat} {a : Line} {w : Walk} (h : (visit D a w).error = none) : w.error = none := by
  cases a <;> simp only [visit] at h <;> grind

/-- If there is no complaint at the start of the file, then there was none at any point. -/
theorem no_error {D : Nat} {l₁ l₂ : Certificate} {w : Walk} (h : ((l₁ ++ l₂).foldr (visit D) w).error = none) :
    (l₂.foldr (visit D) w).error = none := by
  induction l₁ with
  | nil => exact h
  | cons a l ih => exact ih (visit_error h)

theorem coins_eq {D : Nat} {l : Certificate} {w : Walk} (h : (l.foldr (visit D) w).error = none) :
    (l.foldr (visit D) w).coins = (l.filterMap fun | .coin s => some (mask s) | _ => none) ++ w.coins := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    have ih := ih (visit_error h)
    cases a <;> simp only [List.foldr_cons, visit, List.filterMap_cons] at h ⊢ <;> grind

/-- The gauge sets of the walk are those of the theorem. -/
theorem mem_gaugesOf (D : Nat) (c : List Op) (p : Pos) (v : Nat) : v ∈ gaugesOf D c p ↔
    v ≠ 0 ∧ ∃ c₁ op c₂, c = c₁ ++ op :: c₂ ∧ v = (sens D c₂ (after (c₁ ++ [op]) p)).of op.gauge := by
  induction c generalizing p with
  | nil => simp [gaugesOf]
  | cons op c ih =>
    have split : (∃ c₁ op' c₂, op :: c = c₁ ++ op' :: c₂ ∧ v = (sens D c₂ (after (c₁ ++ [op']) p)).of op'.gauge) ↔
        v = (sens D c (op.next p)).of op.gauge ∨
        ∃ c₁ op' c₂, c = c₁ ++ op' :: c₂ ∧ v = (sens D c₂ (after (c₁ ++ [op']) (op.next p))).of op'.gauge := by
      constructor
      · rintro ⟨_ | ⟨a, c₁⟩, op', c₂, h, hv⟩
        · simp only [List.nil_append, List.cons.injEq] at h
          obtain ⟨rfl, rfl⟩ := h
          exact .inl hv
        · simp only [List.cons_append, List.cons.injEq] at h
          obtain ⟨rfl, h⟩ := h
          exact .inr ⟨c₁, op', c₂, h, hv⟩
      · rintro (h | ⟨c₁, op', c₂, rfl, hv⟩)
        · exact ⟨[], op, c, rfl, h⟩
        · exact ⟨op :: c₁, op', c₂, rfl, hv⟩
    rw [split]
    simp only [gaugesOf]
    split <;> simp only [List.mem_cons, ih] <;> grind

theorem after_append (c₁ c₂ : List Op) (p : Pos) : after (c₁ ++ c₂) p = after c₂ (after c₁ p) :=
  List.foldl_append ..

/-- A claimed set is right if and only if it denotes what the backward pass has at the place of the error. -/
theorem flips_iff {c₁ c₂ : List Op} (h : IsIdeal (c₁ ++ c₂)) (hw : Paired (c₁ ++ c₂)) (P : Product) (s : List Nat) :
    Flips (c₁ ++ .error P :: c₂) s ↔ denotes s ((sens (after (c₁ ++ c₂)).dets c₂ (after c₁)).of P) = true := by
  simp only [IsIdeal, Paired, List.mem_append] at h hw
  have key (i : Nat) := flips_error (D := (after (c₁ ++ c₂)).dets) (fun o m => h o (.inl m)) (fun o m => h o (.inr m))
    (fun g a b m => hw g a b (.inr m)) P i
  rw [denotes_iff, Flips]
  refine and_congr_right fun _ => forall_congr' fun i => ?_
  rw [← key, outputs, after_append, after_append]; rfl

theorem flips_iff_flip {c₁ c₂ : List Op} (h : IsIdeal (c₁ ++ c₂)) (hw : Paired (c₁ ++ c₂)) (s : List Nat) :
    Flips (c₁ ++ .flip :: c₂) s ↔
      denotes s ((sens (after (c₁ ++ c₂)).dets c₂ (after c₁)).recs.get ((after c₁).recs - 1)) = true := by
  simp only [IsIdeal, Paired, List.mem_append] at h hw
  have key (i : Nat) := flips_flip (D := (after (c₁ ++ c₂)).dets) (fun o m => h o (.inl m)) (fun o m => h o (.inr m))
    (fun g a b m => hw g a b (.inr m)) i
  rw [denotes_iff, Flips]
  refine and_congr_right fun _ => forall_congr' fun i => ?_
  rw [← key, outputs, after_append, after_append]; rfl

theorem of_x (s : Sens) (q : Nat) : s.of [⟨q, true, false⟩] = s.x.get q := by simp [Sens.of, xorIf]
theorem of_z (s : Sens) (q : Nat) : s.of [⟨q, false, true⟩] = s.z.get q := by simp [Sens.of, xorIf]

theorem Sets.mem_data (t : Sets) {v : Nat} (h : v ≠ 0) : v ∈ t.data.toList ↔ ∃ q, v = t.get q := by
  simp only [Array.mem_toList_iff, Array.mem_iff_getElem, get, Array.getD_eq_getD_getElem?]
  constructor
  · rintro ⟨q, hq, rfl⟩; exact ⟨q, by simp [hq]⟩
  · rintro ⟨q, rfl⟩
    by_cases hq : q < t.data.size
    · exact ⟨q, hq, by simp [hq]⟩
    · simp [hq] at h

/-- **Soundness of the checker.** If `check` accepts a certificate, then every set that the C++ compiler claims in it is
exactly the set of outputs that flip in the frame simulation when this fault is inserted into the circuit; and the claimed
coins are exactly the non-empty effects of the stabilizers of freshly prepared and measured states. -/
theorem check_sound {c : Certificate} (h : check c = none) : c.Correct := by
  simp only [check] at h
  split at h
  case isFalse => simp at h
  rename_i hwf
  split at h
  · simp at h
  rename_i herr
  split at h
  case isFalse => simp at h
  rename_i hcoins
  obtain ⟨hi, hp⟩ := wellFormed_ideal hwf
  -- the walk at a claim `a` between the lines `l₁` and `l₂`
  have at_claim {l₁ l₂ : Certificate} {a : Line} (hc : c = l₁ ++ a :: l₂) (ha : circuitOf (a :: l₂) = circuitOf l₂) :
      circuitOf c = circuitOf l₁ ++ circuitOf l₂ ∧ ∃ w : Walk, w.pos = after (circuitOf l₁) ∧
        w.sens = sens (after (circuitOf c)).dets (circuitOf l₂) (after (circuitOf l₁)) ∧
        (visit (after (circuitOf c)).dets a w).error = none := by
    have hcirc : circuitOf c = circuitOf l₁ ++ circuitOf l₂ := by
      rw [hc, ← ha]; exact List.filterMap_append
    have hw := walk_eq (after (circuitOf c)).dets l₂ (after (circuitOf l₁))
    rw [← after_append, ← hcirc] at hw
    refine ⟨hcirc, _, hw.1, hw.2.1, ?_⟩
    have := herr
    rw [hc] at this
    simpa only [hc, List.foldr_cons] using no_error this
  -- the masks of the claimed coins are the non-empty masks of the stabilizers
  have hw := walk_eq (after (circuitOf c)).dets c {}
  have hcoin := coins_eq herr
  simp only [List.append_nil] at hcoin
  have masks (v : Nat) : (∃ s, .coin s ∈ c ∧ mask s = v) ↔
      v ≠ 0 ∧ ∃ c₁ P c₂, Gauge (circuitOf c) c₁ P c₂ ∧ v = (sens (after (circuitOf c)).dets c₂ (after c₁)).of P := by
    have : (∃ s, .coin s ∈ c ∧ mask s = v) ↔
        v ∈ (c.foldr (visit (after (circuitOf c)).dets) { pos := after (circuitOf c) }).coins := by
      rw [hcoin, List.mem_filterMap]
      constructor
      · rintro ⟨s, hs, rfl⟩; exact ⟨_, hs, rfl⟩
      · rintro ⟨a, ha, h⟩
        cases a <;> simp at h
        exact ⟨_, ha, h⟩
    rw [this, ← List.mem_mergeSort (le := fun a b => decide (a ≤ b)), ← hcoins, mem_normalize, List.mem_append, hw.2.2,
      hw.2.1, mem_gaugesOf, List.mem_filter]
    constructor
    · rintro (⟨h₀, c₁, op, c₂, h, hv⟩ | ⟨h, h₀⟩)
      · exact ⟨h₀, _, _, _, .behind c₁ op c₂ h, hv⟩
      · have h₀ : v ≠ 0 := by simpa using h₀
        obtain ⟨q, hq⟩ := (Sets.mem_data _ h₀).1 h
        exact ⟨h₀, _, _, _, .start q, by rw [of_z]; exact hq⟩
    · rintro ⟨h₀, _, _, c₂, hg, hv⟩
      cases hg with
      | start q =>
        rw [of_z] at hv
        exact .inr ⟨(Sets.mem_data _ h₀).2 ⟨q, hv⟩, by simpa using h₀⟩
      | behind c₁ op c₂ h => exact .inl ⟨h₀, c₁, op, c₂, h, hv⟩
  have gauge_append {c₁ P c₂} (h : Gauge (circuitOf c) c₁ P c₂) : circuitOf c = c₁ ++ c₂ := by
    cases h with
    | start q => rfl
    | behind c₁ op c₂ h => simpa using h
  refine ⟨hwf, ?_, ?_, ?_, ?_⟩
  · intro l₁ q x z l₂ hc
    obtain ⟨happ, w, h₁, h₂, h₃⟩ := at_claim hc rfl
    simp only [visit, h₂] at h₃
    rw [happ] at hi hp h₃
    rw [flips_iff hi hp, flips_iff hi hp, of_x, of_z]
    grind
  · intro l₁ s l₂ hc
    obtain ⟨happ, w, h₁, h₂, h₃⟩ := at_claim hc rfl
    simp only [visit, h₁, h₂] at h₃
    rw [happ] at hi hp h₃
    rw [flips_iff_flip hi hp]
    grind
  · intro s hs
    obtain ⟨h₀, c₁, P, c₂, hg, hv⟩ := (masks (mask s)).1 ⟨s, hs, rfl⟩
    have hinc : increasing s = true := by
      obtain ⟨l₁, l₂, hc⟩ := List.append_of_mem hs
      obtain ⟨-, w, -, -, h₃⟩ := at_claim hc rfl
      simp only [visit] at h₃
      grind
    refine ⟨fun e => h₀ (by rw [e]; rfl), c₁, P, c₂, hg, ?_⟩
    have happ := gauge_append hg
    rw [happ] at hi hp hv
    rw [flips_iff hi hp, ← hv]
    simp [denotes, hinc]
  · intro c₁ P c₂ hg
    have happ := gauge_append hg
    by_cases h₀ : (sens (after (circuitOf c)).dets c₂ (after c₁)).of P = 0
    · left
      rw [happ] at hi hp h₀
      rw [flips_iff hi hp, h₀]; rfl
    · right
      obtain ⟨s, hs, hv⟩ := (masks _).2 ⟨h₀, c₁, P, c₂, hg, rfl⟩
      have hinc : increasing s = true := by
        obtain ⟨l₁, l₂, hc⟩ := List.append_of_mem hs
        obtain ⟨-, w, -, -, h₃⟩ := at_claim hc rfl
        simp only [visit] at h₃
        grind
      refine ⟨s, hs, ?_⟩
      rw [happ] at hi hp hv
      rw [flips_iff hi hp, ← hv]
      simp [denotes, hinc]

end ScalerCore.Clifford
