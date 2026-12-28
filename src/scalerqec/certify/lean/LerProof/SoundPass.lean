import LerProof.SoundSets
/-!
# Soundness of the backward pass: faults, operations and stretches

The functions of the pass get what is left to do as an argument.  So each theorem here says: if the function accepts,
then it went on with this argument, and what it passed on is right.  For the faults of an operation, "right" means that
there is an option for each of them, an edge or nothing, which does what the fault does, and that the accounts have
grown by the shares of these options.
-/
namespace LerProof.Backward
open DecoderProof
open Track
variable {P : Backward}

/-! ## Options -/

/-- For each of the sets `l` there is an option that does what flipping this set does, and the list of these options
satisfies `Φ`. -/
private def Each (names : List Nat) : List Nat → (List (Option Nat) → Prop) → Prop
  | [], Φ => Φ []
  | E :: l, Φ => ∃ o, Does names E o ∧ Each names l fun os => Φ (o :: os)

/-- The options can be used again. -/
private theorem Each.found {names l : List Nat} {Φ : List (Option Nat) → Prop} (h : Each names l Φ) :
    ∃ os, Φ os ∧ ∀ Ψ : List (Option Nat) → Prop, Ψ os → Each names l Ψ := by
  induction l generalizing Φ with
  | nil => exact ⟨[], h, fun _ hΨ => hΨ⟩
  | cons E l ih =>
    obtain ⟨o, ho, h⟩ := h
    obtain ⟨os, hos, again⟩ := ih h
    exact ⟨o :: os, hos, fun _ hΨ => ⟨o, ho, again _ hΨ⟩⟩

/-- First options for the sets `l₁`, then options for the sets `l₂`. -/
private theorem Each.append {names l₁ l₂ : List Nat} {Φ Ψ : List (Option Nat) → Prop} (h : Each names l₁ Φ)
    (next : ∀ os, Φ os → Each names l₂ fun os' => Ψ (os ++ os')) : Each names (l₁ ++ l₂) Ψ := by
  induction l₁ generalizing Φ Ψ with
  | nil => exact next [] h
  | cons E l ih => obtain ⟨o, ho, h⟩ := h; exact ⟨o, ho, ih h fun os hos => next (o :: os) hos⟩

/-- What two channels add to the accounts. -/
private theorem due_append (w : Nat) (c c' : Channel) : due w (c ++ c') = due w c + due w c' := by
  induction c with
  | nil => exact (Nat.zero_add _).symm
  | cons a c ih => rw [List.cons_append, due, due, ih, Nat.add_assoc]

/-- An option with twice the probability is booked like two options. -/
private theorem due_double (w p : Nat) (os : List (Option Nat)) :
    due w (os.map (p + p, ·)) = due w (os.map (p, ·)) + due w (os.map (p, ·)) := by
  induction os with
  | nil => rfl
  | cons o os ih =>
    simp only [List.map_cons, due, ih]
    cases o <;> simp only [Option.elim, Nat.add_mul] <;> omega

/-- The program `f` pays for one fault with the probability `p` for each of the sets `l`: if it accepts, there are
options for these faults, the accounts have grown by their shares, and `f` went on with `k`.  The accounts begin at edge
`lo`. -/
private def Pays (P : Backward) (names : List Nat) (lo : Nat) (l : List Nat) (p : Nat) (f : Next → Next) : Prop :=
  ∀ k hints A, f k hints A = true → Each names l fun os => ∃ hints' A',
    A' * 2 ^ (P.w * lo) = A * 2 ^ (P.w * lo) + due P.w (os.map (p, ·)) ∧ k hints' A' = true

section
variable {names : List Nat} {e lo : Nat}

/-- Pay for some faults, then for others. -/
private theorem Pays.append {l₁ l₂ : List Nat} {p : Nat} {f₁ f₂ : Next → Next} (h₁ : P.Pays names lo l₁ p f₁)
    (h₂ : P.Pays names lo l₂ p f₂) : P.Pays names lo (l₁ ++ l₂) p (fun k => f₁ (f₂ k)) := fun k _ _ h =>
  (h₁ _ _ _ h).append fun os₁ ⟨_, _, e₁, h⟩ => by
    obtain ⟨os₂, ⟨hints, A, e₂, h⟩, again⟩ := (h₂ _ _ _ h).found
    exact again _ ⟨hints, A, by rw [e₂, e₁, List.map_append, due_append, Nat.add_assoc], h⟩

/-- Two faults that do the same are paid as one. -/
private theorem Pays.twice {l : List Nat} {p : Nat} {f : Next → Next} (h : P.Pays names lo l (p + p) f) :
    P.Pays names lo (l ++ l) p f ∧ P.Pays names lo (l ++ 0 :: l) p f := by
  constructor
  all_goals
    intro k hints A hf
    obtain ⟨os, ⟨hints', A', e, hf⟩, again⟩ := (h k hints A hf).found
    rw [due_double] at e
    refine (again (· = os) rfl).append ?_
    rintro _ rfl
  · exact again _ ⟨hints', A', by rw [e, List.map_append, due_append], hf⟩
  · refine ⟨none, .nothing names, again _ ⟨hints', A', ?_, hf⟩⟩
    rw [e, List.map_append, due_append, List.map_cons, due, Option.elim, Nat.zero_add]

/-- The names `e` belong to the edges from number `lo` on.  An empty name stands for the number `2`, which is not a set. -/
def Named (names : List Nat) (e lo : Nat) : Prop := ∀ r, edge e r ≠ 2 → names[lo + r]? = some (edge e r)

/-- A number that can be a set: bit `1` is not used. -/
abbrev Clean (E : Nat) : Prop := E.testBit 1 = false

/-- What `pay` does: a hint names the edge, unless there is nothing to flip. -/
private theorem pay_sound (hN : Named names e lo) {E : Nat} (clean : Clean E) (p : Nat) :
    P.Pays names lo [E] p (P.pay e E p) := by
  intro k hints A h
  rw [pay, choose_eq] at h
  split at h
  · rename_i zero
    obtain rfl := Nat.eq_of_beq_eq_true zero
    exact ⟨none, .nothing names, hints, A, rfl, h⟩
  · cases hints with
    | nil => cases h
    | cons r hints =>
      obtain ⟨hr, h⟩ := test_iff.1 h
      rw [Nat.beq_eq] at hr
      have name := hr ▸ hN r fun two => by rw [Clean, ← hr, two] at clean; exact absurd clean (by decide)
      refine ⟨some (lo + r), .edge name, hints, _, ?_, h⟩
      show (A + p <<< (P.w * r)) * 2 ^ (P.w * lo) = A * 2 ^ (P.w * lo) + (p * 2 ^ (P.w * (lo + r)) + 0)
      rw [Nat.shiftLeft_eq, Nat.add_mul, Nat.mul_assoc, ← Nat.pow_add, Nat.mul_add, Nat.add_comm (P.w * r)]; rfl

/-- XOR of the set `v` with some of the `sets`, for each choice, in the order of `mixed`. -/
private def mixes : List Nat → Nat → List Nat
  | [], v => [v]
  | g :: sets, v => mixes sets v ++ mixes sets (v ^^^ g)

/-- The same without `v`, and without the choice of nothing, in the order of `fresh`. -/
private def freshes : List Nat → List Nat
  | [] => []
  | g :: sets => freshes sets ++ mixes sets g

/-- The first choice is that of nothing. -/
private theorem mixes_zero (sets : List Nat) : mixes sets 0 = 0 :: freshes sets := by
  induction sets with
  | nil => rfl
  | cons g sets ih => rw [mixes, ih, Nat.zero_xor]; rfl

/-- What `mixed` does.  If a set is empty, one hint pays for two faults. -/
private theorem mixed_sound (hN : Named names e lo) {b : Nat} {sets : List Nat} (hs : ∀ g ∈ sets, Clean (wide b g))
    {v : Nat} (hv : Clean (wide b v)) (p : Nat) :
    P.Pays names lo ((mixes sets v).map (wide b)) p (P.mixed b e sets v p) := by
  induction sets generalizing v p with
  | nil => exact pay_sound hN hv p
  | cons g sets ih =>
    rw [List.forall_mem_cons] at hs
    rw [mixes, List.map_append]
    cases g with
    | zero => rw [Nat.xor_zero]; exact (ih hs.2 hv (p + p)).twice.1
    | succ g => exact (ih hs.2 hv p).append (ih hs.2 (by rw [Clean, wide_xor, Nat.testBit_xor, hv, hs.1]; rfl) p)

/-- What `fresh` does. -/
private theorem fresh_sound (hN : Named names e lo) {b : Nat} {sets : List Nat} (hs : ∀ g ∈ sets, Clean (wide b g))
    (p : Nat) : P.Pays names lo ((freshes sets).map (wide b)) p (P.fresh b e sets p) := by
  induction sets generalizing p with
  | nil => exact fun _ hints A h => ⟨hints, A, rfl, h⟩
  | cons g sets ih =>
    rw [List.forall_mem_cons] at hs
    rw [freshes, List.map_append]
    cases g with
    | zero => rw [mixes_zero, List.map_cons, wide_zero]; exact (ih hs.2 (p + p)).twice.2
    | succ g => exact (ih hs.2 p).append (mixed_sound hN hs.2 hs.1 p)

/-! ## Noisy operations -/

/-- The sets of the listed qubits together. -/
private theorem wide_gather (b x v u : Nat) (l : List Nat) :
    wide b (P.gather x l v) ^^^ u = combine (P.sets b x) (wide b v ^^^ u) l := by
  induction l with
  | nil => rfl
  | cons q l ih =>
    show wide b (P.part x q ^^^ P.gather x l v) ^^^ u = P.sets b x q ^^^ combine (P.sets b x) (wide b v ^^^ u) l
    rw [wide_xor, Nat.xor_assoc, ih]; rfl

/-- The pass computes what a fault flips. -/
private theorem effect_eq (b X Z : Nat) (a : Fault) :
    P.effect b X Z a = Track.effect (P.sets b X) (P.sets b Z) P.results.get a := by
  have results (l : List Nat) :
      (List.rec 0 (fun i _ ih => Nat.xor (P.results.get i) ih) l : Nat) = combine P.results.get 0 l := by
    induction l with
    | nil => rfl
    | cons i l ih => rw [combine, ← ih]; rfl
  show wide b (P.gather X a.x (P.gather Z a.z 0)) ^^^ _ = _
  rw [wide_gather, wide_gather, wide_zero, Nat.zero_xor, results]; rfl

/-- The pass went on with `k` after it had booked the faults `l` of one operation: a channel does the same as these
faults, and the accounts have grown by its shares. -/
private def Booked (P : Backward) (names : List Nat) (lo den b X Z : Nat) (l : List Fault) (A : Nat) (k : Next) : Prop :=
  ∃ c hints A', Acts names (P.sets b X) (P.sets b Z) P.results.get l c ∧ mass c ≤ den ∧
    A' * 2 ^ (P.w * lo) = A * 2 ^ (P.w * lo) + due P.w c ∧ k hints A' = true

/-- The same option for a set in another form. -/
private theorem same {E E' : Nat} {o : Option Nat} (h : Does names E o) (e : E' = E) : Does names E' o := e ▸ h

section
variable {den b X Z p q A : Nat} {hints : List Nat} (hN : Named names e lo)
  (clean : ∀ a, Clean (Track.effect (P.sets b X) (P.sets b Z) P.results.get a))

include clean in
/-- The sets of the qubits do not use bit `1`. -/
private theorem clean_parts (q : Nat) : Clean (wide b (P.part X q)) ∧ Clean (wide b (P.part Z q)) := by
  have x := clean ⟨0, [q], [], []⟩
  have z := clean ⟨0, [], [q], []⟩
  simp only [Track.effect, combine, Nat.xor_zero] at x z
  exact ⟨x, z⟩

include hN clean

/-- Any faults, one by one. -/
private theorem faults_sound {l : List Fault} {k : Next} (h : P.faults b e X Z l den k hints A = true) :
    P.Booked names lo den b X Z l A k := by
  induction l generalizing den hints A with
  | nil => exact ⟨[], hints, A, .nil, Nat.zero_le _, rfl, h⟩
  | cons a l ih =>
    obtain ⟨hp, h⟩ := test_iff.1 h
    rw [Nat.ble_eq] at hp
    obtain ⟨o, ho, _, _, e₁, h⟩ := pay_sound hN (effect_eq b X Z a ▸ clean a) a.p _ _ _ h
    obtain ⟨c, hints', A', hc, hm, e₂, h⟩ := ih h
    refine ⟨(a.p, o) :: c, hints', A', .cons (effect_eq b X Z a ▸ ho) hc, ?_, ?_, h⟩
    · rw [mass]; exact Nat.add_le_of_le_sub' hp hm
    · rw [e₂, e₁]; simp only [List.map, due, Nat.add_zero, Nat.add_assoc]

/-- A bit flip. -/
private theorem flipX_sound {k : Step} (h : P.onFlipX den b e p q k X Z hints A = true) :
    P.Booked names lo den b X Z [⟨p, [q], [], []⟩] A (k X Z) := by
  obtain ⟨hp, h⟩ := test_iff.1 h
  obtain ⟨o, ho, hints', A', e, h⟩ := fresh_sound hN (by simpa using (clean_parts clean q).1) p _ _ _ h
  exact ⟨[(p, o)], hints', A', .cons (same ho (Nat.xor_zero _)) .nil, Nat.le_of_ble_eq_true hp, e, h⟩

/-- A phase flip. -/
private theorem flipZ_sound {k : Step} (h : P.onFlipZ den b e p q k X Z hints A = true) :
    P.Booked names lo den b X Z [⟨p, [], [q], []⟩] A (k X Z) := by
  obtain ⟨hp, h⟩ := test_iff.1 h
  obtain ⟨o, ho, hints', A', e, h⟩ := fresh_sound hN (by simpa using (clean_parts clean q).2) p _ _ _ h
  exact ⟨[(p, o)], hints', A', .cons (same ho (Nat.xor_zero _)) .nil, Nat.le_of_ble_eq_true hp, e, h⟩

/-- The three faults of `Op.depolarize1`.  The options are found in the order of `freshes`. -/
private theorem one_sound {k : Step} (h : P.onOne den b e p q k X Z hints A = true) :
    P.Booked names lo den b X Z [⟨p, [q], [], []⟩, ⟨p, [q], [q], []⟩, ⟨p, [], [q], []⟩] A (k X Z) := by
  obtain ⟨hp, h⟩ := test_iff.1 h
  have cq := clean_parts clean q
  obtain ⟨o₁, h₁, o₂, h₂, o₃, h₃, hints', A', e, h⟩ := fresh_sound hN (by simpa using And.intro cq.2 cq.1) p _ _ _ h
  refine ⟨[(p, o₁), (p, o₃), (p, o₂)], hints', A', ?acts, ?mass, ?due, h⟩
  case acts =>
    refine .cons (same h₁ ?_) <| .cons (same h₃ ?_) <| .cons (same h₂ ?_) .nil
    all_goals simp only [Track.effect, combine, sets, wide_xor, Nat.xor_zero] <;> ac_rfl
  case mass =>
    refine Nat.le_trans (Nat.le_of_eq ?_) (Nat.le_of_ble_eq_true hp)
    simp only [mass, Nat.mul_eq, Nat.succ_mul, Nat.zero_mul]; ac_rfl
  case due => rw [e]; simp only [List.map, due]; ac_rfl

/-- The fifteen faults of `Op.depolarize2`. -/
private theorem two_sound {r : Nat} {k : Step} (h : P.onTwo den b e p q r k X Z hints A = true) :
    ∃ l, Op.depolarize2 p q r = .noise l ∧ P.Booked names lo den b X Z l A (k X Z) := by
  obtain ⟨hp, h⟩ := test_iff.1 h
  have cq := clean_parts clean q
  have cr := clean_parts clean r
  obtain ⟨o₁, h₁, o₂, h₂, o₃, h₃, o₄, h₄, o₅, h₅, o₆, h₆, o₇, h₇, o₈, h₈, o₉, h₉, o₁₀, h₁₀, o₁₁, h₁₁, o₁₂, h₁₂, o₁₃, h₁₃,
    o₁₄, h₁₄, o₁₅, h₁₅, hints', A', e, h⟩ := fresh_sound hN (by simpa using ⟨cq.2, cr.2, cq.1, cr.1⟩) p _ _ _ h
  refine ⟨_, rfl, [(p, o₁), (p, o₅), (p, o₄), (p, o₂), (p, o₃), (p, o₇), (p, o₆), (p, o₁₀), (p, o₁₁), (p, o₁₅), (p, o₁₄),
    (p, o₈), (p, o₉), (p, o₁₃), (p, o₁₂)], hints', A', ?acts, ?mass, ?due, h⟩
  case acts =>
    refine .cons (same h₁ ?_) <| .cons (same h₅ ?_) <| .cons (same h₄ ?_) <| .cons (same h₂ ?_) <| .cons (same h₃ ?_) <|
      .cons (same h₇ ?_) <| .cons (same h₆ ?_) <| .cons (same h₁₀ ?_) <| .cons (same h₁₁ ?_) <| .cons (same h₁₅ ?_) <|
      .cons (same h₁₄ ?_) <| .cons (same h₈ ?_) <| .cons (same h₉ ?_) <| .cons (same h₁₃ ?_) <| .cons (same h₁₂ ?_) .nil
    all_goals simp only [Track.effect, combine, sets, wide_xor, Nat.xor_zero] <;> ac_rfl
  case mass =>
    refine Nat.le_trans (Nat.le_of_eq ?_) (Nat.le_of_ble_eq_true hp)
    simp only [mass, Nat.mul_eq, Nat.succ_mul, Nat.zero_mul]; ac_rfl
  case due => rw [e]; simp only [List.map, due]; ac_rfl

end

/-! ## Operations -/

/-- One gate, backwards: the pass goes on with the sets before the gate. -/
private theorem gate_sound (hP : P.Masks) {op : Op} (hop : ∀ l, op ≠ .noise l) {den b X Z A : Nat} {hints : List Nat}
    {k : Step} (h : P.onGate den b e op k X Z hints A = true) :
    ∃ X' Z' hints', P.sets b X' = bitsBefore (P.sets b X) (P.sets b Z) P.results.get op ∧
      P.sets b Z' = phasesBefore (P.sets b X) (P.sets b Z) op ∧ k X' Z' hints' A = true := by
  have lt (x q) := part_lt hP x q
  have cancel (u v : Nat) : u ^^^ (u ^^^ v) = v := by rw [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]
  cases op with
  | noise l => exact absurd rfl (hop l)
  | H q =>
    have both : P.part X q ^^^ P.part Z q < 2 ^ P.K := Nat.xor_lt_two_pow (lt X q) (lt Z q)
    refine ⟨_, _, hints, (sets_mix hP both ..).trans ?_, (sets_mix hP both ..).trans ?_, h⟩ <;> rw [wide_xor] <;> funext j
    · exact congrArg (ite (j = q) · _) (cancel _ _)
    · exact congrArg (ite (j = q) · _) ((congrArg (_ ^^^ ·) (Nat.xor_comm _ _)).trans (cancel _ _))
  | S q => exact ⟨_, _, hints, sets_mix hP (lt Z q) .., rfl, h⟩
  | CX a c => exact ⟨_, _, hints, sets_mix hP (lt X c) .., sets_mix hP (lt Z a) .., h⟩
  | CZ a c =>
    change (if! (Nat.beq a c) then false else k (P.mix (P.mix X a (P.part Z c)) c (P.part Z a)) Z hints A : Bool) = true at h
    rw [choose_eq] at h
    split at h
    · cases h
    · rename_i ne
      refine ⟨_, _, hints, (sets_mix hP (lt Z a) ..).trans ?_, rfl, h⟩
      rw [sets_mix hP (lt Z c)]
      funext j
      have ne : a ≠ c := fun e => ne (e ▸ Nat.beq_refl a)
      by_cases ha : j = a <;> by_cases hc : j = c <;> simp_all [bitsBefore, sets]
  | R q =>
    refine ⟨_, _, hints, (sets_mix hP (lt X q) ..).trans ?_, (sets_mix hP (lt Z q) ..).trans ?_, h⟩
    all_goals funext j; exact congrArg (ite (j = q) · _) (Nat.xor_self _)
  | M q i =>
    cases hints with
    | nil => cases h
    | cons v hints =>
      obtain ⟨hv, h⟩ := test_iff.1 h
      obtain ⟨hr, h⟩ := test_iff.1 h
      rw [Nat.ble_eq, hP.le_low] at hv
      rw [Nat.beq_eq] at hr
      exact ⟨_, _, hints, (sets_mix hP hv ..).trans (by rw [← hr]; rfl), rfl, h⟩

section
variable {den b A : Nat} {view : (Nat → Bool) → Nat} {ops : List Op} {cs : List Channel} {hints : List Nat} {k : Step}

/-- The pass went on with `k`, and what it passed on is right for the operations `ops`: the sets, and the accounts,
which have grown by as much as the loads have grown since the channels were `cs`. -/
private def Reached (P : Backward) (den : Nat) (view : (Nat → Bool) → Nat) (names : List Nat) (lo b : Nat) (ops : List Op)
    (cs : List Channel) (A : Nat) (k : Step) : Prop :=
  ∃ X Z cs' hints A', Tail den view names P.results.get ops (P.sets b X) (P.sets b Z) cs' ∧
    A' * 2 ^ (P.w * lo) + owed P.w names.length cs = A * 2 ^ (P.w * lo) + owed P.w names.length cs' ∧ k X Z hints A' = true

variable (hP : P.Masks) (hN : Named names e lo) (seen : ∀ m, Clean (view m)) {X Z : Nat}
  (tail : Tail den view names P.results.get ops (P.sets b X) (P.sets b Z) cs)

include seen tail in
/-- Whatever a fault flips can be seen. -/
private theorem clean_effect (a : Fault) : Clean (Track.effect (P.sets b X) (P.sets b Z) P.results.get a) := by
  have := congrArg (Nat.testBit · 1) (tail.tracks.hit .none a)
  simpa [seen _] using this.symm

include tail in
/-- The faults of an operation are booked. -/
private theorem Booked.reached {l : List Fault} (h : P.Booked names lo den b X Z l A (k X Z)) :
    P.Reached den view names lo b (.noise l :: ops) cs A k := by
  obtain ⟨c, hints, A', acts, small, e, h⟩ := h
  exact ⟨X, Z, c :: cs, hints, A', tail.noise acts small, by rw [e, acts.owed_cons, Nat.add_assoc], h⟩

include hP hN seen tail

/-- One operation, backwards. -/
private theorem back_sound {c : Code} (h : P.back den b e c k X Z hints A = true) :
    P.Reached den view names lo b (c.op :: ops) cs A k := by
  have clean := clean_effect seen tail
  cases c with
  | gate op =>
    by_cases hop : ∀ l, op ≠ .noise l
    · obtain ⟨X', Z', hints', hX, hZ, h⟩ := gate_sound hP hop h
      exact ⟨X', Z', cs, hints', A, hX ▸ hZ ▸ tail.gate hop, rfl, h⟩
    · obtain ⟨l, rfl⟩ : ∃ l, op = .noise l := by simpa using hop
      exact (faults_sound hN clean h).reached tail
  | flipX p q => exact (flipX_sound hN clean h).reached tail
  | flipZ p q => exact (flipZ_sound hN clean h).reached tail
  | one p q => exact (one_sound hN clean h).reached tail
  | two p q r =>
    obtain ⟨l, e, h⟩ := two_sound hN clean h
    show P.Reached den view names lo b (.depolarize2 p q r :: ops) cs A k
    exact e ▸ h.reached tail

/-- Some operations, backwards. -/
private theorem sweep_sound {codes : List Code} (h : P.sweep den b e codes k X Z hints A = true) :
    P.Reached den view names lo b (codes.map Code.op ++ ops) cs A k := by
  induction codes generalizing k with
  | nil => exact ⟨X, Z, cs, hints, A, tail, rfl, h⟩
  | cons c codes ih =>
    obtain ⟨X₁, Z₁, cs₁, hints₁, A₁, tail₁, e₁, h⟩ := ih h
    obtain ⟨X₂, Z₂, cs₂, hints₂, A₂, tail₂, e₂, h⟩ := back_sound hP hN seen tail₁ h
    exact ⟨X₂, Z₂, cs₂, hints₂, A₂, tail₂, by omega, h⟩

end

/-! ## Stretches -/

/-- The names that a stretch refers to are a part of all names. -/
private theorem named_window (hP : P.Masks) (hN : Named names P.edges 0)
    (h : Nat.land (Nat.shiftRight P.edges (Nat.mul 33 lo)) P.window = e) : Named names e lo := fun r two => by
  have name (x i : Nat) : edge x i = ends (lane 33 x i) := congrArg ends (land_mask (n := 33) rfl)
  rw [land_mask hP.window] at h
  have shift : lane 33 e r = if r < P.span then lane 33 P.edges (r + lo) else 0 := by
    rw [← h, lane_mod]; exact congrArg (ite _ · _) (lane_shiftRight ..)
  rw [name, shift] at two ⊢
  split at two
  · rename_i inside
    rw [if_pos inside, ← name, Nat.add_comm r]
    rw [← name, Nat.add_comm r] at two
    have := hN (lo + r) two
    rwa [Nat.zero_add] at this
  · exact absurd rfl two

/-- One stretch, backwards.  The accounts `acc` begin at edge `lo`. -/
private theorem stretch_sound (hP : P.Masks) (hN : Named names P.edges 0) {view : (Nat → Bool) → Nat}
    (seen : ∀ m, Clean (view m)) {den c b s b' X Z X' Z' acc : Nat} {codes : List Code} {hints : List Nat}
    (h : P.stretchOk den codes c b s b' lo e X Z X' Z' hints acc = true) {ops : List Op} {cs : List Channel}
    (tail : Tail den view names P.results.get ops (P.sets b X) (P.sets b Z) cs) :
    codes.length ≤ c ∧ ∃ cs',
      Tail den view names P.results.get (codes.map Code.op ++ ops) (P.sets b' X') (P.sets b' Z') cs' ∧
      acc * 2 ^ (P.w * lo) + owed P.w names.length cs = owed P.w names.length cs' := by
  have count (l : List Code) : (List.rec 0 (fun _ _ ih => Nat.succ ih) l : Nat) = l.length := by
    induction l with
    | nil => rfl
    | cons _ _ ih => rw [List.length_cons, ← ih]
  simp only [stretchOk, test_iff, Nat.beq_eq, Nat.ble_eq, count] at h
  obtain ⟨hb, hc, he, h⟩ := h
  obtain ⟨X₁, Z₁, cs', _, A, tail, e, h⟩ := sweep_sound hP (named_window hP hN he) seen tail h
  simp only [arrive, test_iff, Nat.beq_eq] at h
  obtain ⟨rfl, hX, hZ⟩ := h
  rw [move_sound hP hX hb, move_sound hP hZ hb]
  exact ⟨hc, cs', tail, by rw [e, Nat.zero_mul, Nat.zero_add]⟩

/-- **All stretches, backwards.**  The noise of the operations acts like some channels, and the accounts are the loads
of these. -/
theorem Passes.sound (hP : P.Masks) (hN : Named names P.edges 0) {view : (Nat → Bool) → Nat}
    (seen : ∀ m, Clean (view m)) (hv : Views P.results.get view) {den b X Z n : Nat} {ops : List Op} {accs : List Nat}
    (h : P.Passes den ops b X Z accs n) :
    ∃ cs, Tail den view names P.results.get ops (P.sets b X) (P.sets b Z) cs ∧ accs.sum = owed P.w names.length cs ∧
      ops.length ≤ n := by
  induction h with
  | done b =>
    have zero : owed P.w names.length [] ≤ names.length * 0 := tot_le_mul fun i _ => by simp [load]
    exact ⟨[], sets_zero hP b ▸ .nil hv, (Nat.le_zero.1 zero).symm, Nat.le_refl 0⟩
  | more h same _ ih =>
    obtain ⟨cs, tail, sum, len⟩ := ih
    obtain ⟨hc, cs', tail, e⟩ := stretch_sound hP hN seen h tail
    refine ⟨cs', same ▸ tail, ?_, ?_⟩
    · rw [List.sum_cons, sum, ← e]; exact congrArg (· + _) (Nat.shiftLeft_eq _ _)
    · rw [← same, List.length_append, List.length_map]; exact Nat.add_le_add hc len

end

end LerProof.Backward
