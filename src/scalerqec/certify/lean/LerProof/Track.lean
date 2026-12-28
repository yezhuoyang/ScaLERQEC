import LerProof.SoundSweep
import LerProof.Couple
/-!
# A backward pass, seen from the outside

A pass that goes backwards through a circuit can store its sets in many ways.  This file has the part of the soundness
proof that does not depend on this.  The sets are given as functions: `X q` is what one more bit flip of qubit `q`,
inserted at some point of the circuit, changes at the end, `Z q` is the same for a phase flip, and `R i` is what
inverting the measurement result `i` changes.  Then every step of a pass is a local fact about one operation.  The
result is that the noise of the circuit acts on the followed detectors like a list of channels on the edges of the
matching graph.
-/
namespace LerProof.Track
open DecoderProof
open Sweep (finish below_gate below_noise finish_none)

/-- `view` reads the followed detectors from the results: inverting result `i` flips the set `R i`. -/
def Views (R : Nat → Nat) (view : (Nat → Bool) → Nat) : Prop := ∀ m i, view (invert m [i]) = view m ^^^ R i

/-! ## Flips move through the operations -/

/-- A bit flip of qubit `j` before an operation, moved behind it. -/
private def bitFlip : Op → Nat → Fault
  | .H q, j => ⟨0, if j = q then [] else [j], if j = q then [j] else [], []⟩
  | .S q, j => ⟨0, [j], if j = q then [q] else [], []⟩
  | .CX a b, j => ⟨0, if j = a then [j, b] else [j], [], []⟩
  | .CZ a b, j => ⟨0, [j], if j = a then [b] else if j = b then [a] else [], []⟩
  | .R q, j => ⟨0, if j = q then [] else [j], [], []⟩
  | .M q i, j => ⟨0, [j], [], if j = q then [i] else []⟩
  | .noise _, j => ⟨0, [j], [], []⟩

/-- A phase flip of qubit `j` before an operation, moved behind it. -/
private def phaseFlip : Op → Nat → Fault
  | .H q, j => ⟨0, if j = q then [j] else [], if j = q then [] else [j], []⟩
  | .CX a b, j => ⟨0, [], if j = b then [j, a] else [j], []⟩
  | .R q, j => ⟨0, [], if j = q then [] else [j], []⟩
  | _, j => ⟨0, [], [j], []⟩

/-- Frames with the same entries are equal. -/
private theorem frame_ext {s t : PauliFrame} (hx : ∀ i, s.x i = t.x i) (hz : ∀ i, s.z i = t.z i)
    (hm : ∀ i, s.m i = t.m i) : s = t := by
  cases s; cases t; cases funext hx; cases funext hz; cases funext hm; rfl

/-- The two values of an entry, for `grind`. -/
private theorem entry (f : Nat → Bool) (i : Nat) : f i = true ∨ f i = false := by cases f i <;> simp

/-- Moving a bit flip behind an operation does not change the frame. -/
private theorem spread_bit (op : Op) (s : PauliFrame) (j : Nat) :
    op.spread (s.hit ⟨0, [j], [], []⟩) = (op.spread s).hit (bitFlip op j) := by
  have hx := entry s.x; have hz := entry s.z; have hm := entry s.m
  cases op <;> apply frame_ext <;> intro i <;> simp only [Op.spread, PauliFrame.hit, bitFlip] <;> grind [invert]

/-- Moving a phase flip behind an operation does not change the frame. -/
private theorem spread_phase (op : Op) (s : PauliFrame) (j : Nat) :
    op.spread (s.hit ⟨0, [], [j], []⟩) = (op.spread s).hit (phaseFlip op j) := by
  have hx := entry s.x; have hz := entry s.z; have hm := entry s.m
  cases op <;> apply frame_ext <;> intro i <;> simp only [Op.spread, PauliFrame.hit, phaseFlip] <;> grind [invert]

/-- An inverted result stays inverted. -/
private theorem spread_result (op : Op) (s : PauliFrame) (i : Nat) :
    op.spread (s.hit ⟨0, [], [], [i]⟩) = (op.spread s).hit ⟨0, [], [], [i]⟩ := by
  have hx := entry s.x; have hz := entry s.z; have hm := entry s.m
  cases op <;> apply frame_ext <;> intro i <;> simp only [Op.spread, PauliFrame.hit] <;> grind [invert]

/-! ## Derivatives -/

/-- XOR of the sets of the listed qubits or results, and of the set `v`. -/
def combine (S : Nat → Nat) (v : Nat) : List Nat → Nat
  | [] => v
  | j :: l => S j ^^^ combine S v l

/-- What the fault `a` flips. -/
def effect (X Z R : Nat → Nat) (a : Fault) : Nat := combine X (combine Z (combine R 0 a.m) a.z) a.x

/-- `X`, `Z` and `R` are the derivatives of `V`: what one more flip of a qubit or of a result changes. -/
structure Tracks (V : PauliFrame → Nat) (X Z R : Nat → Nat) : Prop where
  x : ∀ s j, V (s.hit ⟨0, [j], [], []⟩) = V s ^^^ X j
  z : ∀ s j, V (s.hit ⟨0, [], [j], []⟩) = V s ^^^ Z j
  m : ∀ s i, V (s.hit ⟨0, [], [], [i]⟩) = V s ^^^ R i

/-- Invert the listed entries one by one. -/
private theorem combine_invert {S : Nat → Nat} {F : (Nat → Bool) → Nat} (h : ∀ f q, F (invert f [q]) = F f ^^^ S q)
    {f : Nat → Bool} {u v : Nat} (hf : F f = u ^^^ v) (l : List Nat) : F (invert f l) = u ^^^ combine S v l := by
  induction l with
  | nil => exact hf
  | cons q l ih =>
    have := h (invert f l) q
    rwa [ih, Nat.xor_assoc, Nat.xor_comm (combine S v l)] at this

/-- The effect of a fault is made up of the derivatives. -/
theorem Tracks.hit {V : PauliFrame → Nat} {X Z R : Nat → Nat} (h : Tracks V X Z R) (s : PauliFrame) (a : Fault) :
    V (s.hit a) = V s ^^^ effect X Z R a :=
  have m := combine_invert (F := (V ⟨s.x, s.z, ·⟩)) (h.m ⟨_, _, ·⟩) (Nat.xor_zero _).symm a.m
  have z := combine_invert (F := (V ⟨s.x, ·, invert s.m a.m⟩)) (h.z ⟨_, ·, _⟩) m a.z
  combine_invert (F := (V ⟨·, invert s.z a.z, invert s.m a.m⟩)) (h.x ⟨·, _, _⟩) z a.x

/-- What a bit flip of qubit `j` flips before a gate, from the sets after it. -/
def bitsBefore (X Z R : Nat → Nat) : Op → Nat → Nat
  | .H q, j => if j = q then Z q else X j
  | .S q, j => if j = q then X q ^^^ Z q else X j
  | .CX a b, j => if j = a then X a ^^^ X b else X j
  | .CZ a b, j => if j = a then X a ^^^ Z b else if j = b then X b ^^^ Z a else X j
  | .R q, j => if j = q then 0 else X j
  | .M q i, j => if j = q then X q ^^^ R i else X j
  | .noise _, j => X j

/-- What a phase flip of qubit `j` flips before a gate, from the sets after it. -/
def phasesBefore (X Z : Nat → Nat) : Op → Nat → Nat
  | .H q, j => if j = q then X q else Z j
  | .CX a b, j => if j = b then Z b ^^^ Z a else Z j
  | .R q, j => if j = q then 0 else Z j
  | _, j => Z j

/-- The derivatives before an operation, from those after it. -/
theorem Tracks.before {V : PauliFrame → Nat} {X Z R : Nat → Nat} (h : Tracks V X Z R) (op : Op) :
    Tracks (fun s => V (op.spread s)) (bitsBefore X Z R op) (phasesBefore X Z op) R where
  x s j := by
    rw [spread_bit, h.hit]
    congr 1; cases op <;> simp only [effect, bitFlip, bitsBefore] <;> grind [combine]
  z s j := by
    rw [spread_phase, h.hit]
    congr 1; cases op <;> simp only [effect, phaseFlip, phasesBefore] <;> grind [combine]
  m s i := by rw [spread_result, h.m]

/-! ## Faults of one operation -/

/-- A choice of edges, seen from the followed detectors, after one more edge was toggled. -/
private theorem pick_toggle {names : List Nat} {i d : Nat} (h : names[i]? = some d) (y : Choice) :
    pick names (toggle y (some i)) = pick names y ^^^ d := by
  induction names generalizing i y with
  | nil => simp at h
  | cons c names ih =>
    cases i with
    | zero =>
      obtain rfl : c = d := by simpa using h
      show (if !y 0 then c else 0) ^^^ pick names (fun j => y (j + 1)) = _
      rw [pick]; cases y 0 <;> grind
    | succ i =>
      have rest : (fun j => toggle y (some (i + 1)) (j + 1)) = toggle (fun j => y (j + 1)) (some i) := by
        funext j; simp [toggle, put]
      rw [pick, pick, rest, ih (by simpa using h), Nat.xor_assoc]; simp [toggle, put]

/-- The option `e` toggles an edge, or nothing.  Seen from the followed detectors, this flips the set `E`.  The list
`names` has the sets that the edges flip. -/
structure Does (names : List Nat) (E : Nat) (e : Option Nat) : Prop where
  named : ∀ i, e = some i → i < names.length
  flips : ∀ y, pick names (toggle y e) = pick names y ^^^ E

/-- No edge flips nothing. -/
theorem Does.nothing (names : List Nat) : Does names 0 none := ⟨nofun, fun _ => (Nat.xor_zero _).symm⟩

/-- An edge flips the set that is listed for it. -/
theorem Does.edge {names : List Nat} {i E : Nat} (h : names[i]? = some E) : Does names E (some i) :=
  ⟨fun _ e => Option.some.inj e ▸ (List.getElem?_eq_some_iff.1 h).1, pick_toggle h⟩

/-- The channel has one option for each fault, with the same probability, which does what the fault does. -/
inductive Acts (names : List Nat) (X Z R : Nat → Nat) : List Fault → Channel → Prop
  | nil : Acts names X Z R [] []
  | cons {a : Fault} {l : List Fault} {e : Option Nat} {c : Channel} (h : Does names (effect X Z R a) e)
      (rest : Acts names X Z R l c) : Acts names X Z R (a :: l) ((a.p, e) :: c)

/-- The noisy operations as channels.  Each fault has its probability, and its mark is that of the results which it inverts
if no other fault occurs. -/
def channels (mark : (Nat → Bool) → Option Nat) : List Op → List Channel
  | [] => []
  | .noise l :: ops => (l.map fun a => (a.p, mark (finish ops (PauliFrame.none.hit a)).m)) :: channels mark ops
  | _ :: ops => channels mark ops

/-- The loads of the channels as one number, with a lane of width `w` for each of `n` edges. -/
def owed (w n : Nat) (cs : List Channel) : Nat := tot n fun i => load i cs * 2 ^ (w * i)

/-- What one channel adds to this number. -/
def due (w : Nat) : Channel → Nat
  | [] => 0
  | a :: c => a.2.elim 0 (fun i => a.1 * 2 ^ (w * i)) + due w c

/-- A fault adds its probability to the account of its edge. -/
private theorem tot_due {n p : Nat} {e : Option Nat} (he : ∀ i, e = some i → i < n) (f c : Nat → Nat) :
    tot n (fun j => ((if e = some j then p else 0) + f j) * c j) =
      e.elim 0 (fun i => p * c i) + tot n fun j => f j * c j := by
  cases e with
  | none => simp
  | some i =>
    have hi := he i rfl
    clear he
    induction n with
    | zero => omega
    | succ n ih =>
      simp only [tot, Option.elim_some, Option.some.injEq] at ih ⊢
      by_cases h : i = n
      · subst h
        rw [if_pos rfl, tot_congr' (g := fun j => f j * c j) fun j hj => by rw [if_neg (by omega), Nat.zero_add]]
        rw [Nat.add_mul, Nat.add_assoc]
      · rw [if_neg h, ih (by omega), Nat.zero_add, Nat.add_left_comm]

section
variable {names : List Nat} {X Z R : Nat → Nat}

/-- One more channel. -/
theorem Acts.owed_cons {l : List Fault} {c : Channel} (h : Acts names X Z R l c) (w : Nat) (cs : List Channel) :
    owed w names.length (c :: cs) = due w c + owed w names.length cs := by
  induction h with
  | nil => simp only [owed, load, share, due, Nat.zero_add]
  | cons h _ ih =>
    simp only [owed, load, share, due, Nat.add_assoc, tot_due h.named] at ih ⊢
    rw [ih]

/-- A channel flips only edges with a name. -/
private theorem Acts.outside {l : List Fault} {c : Channel} (h : Acts names X Z R l c) {i : Nat}
    (hi : names.length ≤ i) : share i c = 0 := by
  induction h with
  | nil => rfl
  | cons h _ ih => rw [share, ih, if_neg fun e => Nat.not_lt.2 hi (h.named i e)]

/-- Compare the expected values after one operation, case by case. -/
private theorem Acts.le {l : List Fault} {c : Channel} (h : Acts names X Z R l c) {den : Nat}
    {f : PauliFrame → Rat} {g : Choice → Rat} {s : PauliFrame} {y : Choice} (hs : f s ≤ g y)
    (hf : ∀ a e, Does names (effect X Z R a) e → f (s.hit a) ≤ g (toggle y e)) {rest : Rat}
    (hr : (mass c : Rat) / den ≤ rest) : oneOf den f s l rest ≤ oneEdge den g y c rest := by
  induction h generalizing rest with
  | nil => exact Rat.mul_le_mul_of_nonneg_left hs (Rat.le_trans (ratio_nonneg 0 den) hr)
  | @cons a l e c h _ ih =>
    have first := Rat.mul_le_mul_of_nonneg_left (hf a e h) (ratio_nonneg a.p den)
    have others := ih (rest := rest - (a.p : Rat) / den) (by rw [mass, Rat.natCast_add] at hr; grind)
    exact Rat.le_trans (Rat.add_le_add_right.2 first) (Rat.add_le_add_left.2 others)

/-- If it is known what the options do, the channel is known. -/
private theorem Acts.marks {l : List Fault} {c : Channel} (h : Acts names X Z R l c) {mark : Fault → Option Nat}
    (known : ∀ a e, Does names (effect X Z R a) e → mark a = e) : c = l.map fun a => (a.p, mark a) := by
  induction h with
  | nil => rfl
  | cons h _ ih => rw [List.map_cons, known _ _ h, ← ih]

/-- The channel has the total probability of the faults. -/
private theorem Acts.mass {l : List Fault} {c : Channel} (h : Acts names X Z R l c) : mass c = (l.map Fault.p).sum := by
  induction h with
  | nil => rfl
  | cons _ _ ih => rw [LerProof.mass, ih, List.map_cons, List.sum_cons]

/-- A fraction of a sum. -/
private theorem part_add (p q den : Nat) : ((p + q : Nat) : Rat) / den = (p : Rat) / den + (q : Rat) / den := by
  rw [Rat.natCast_add]; grind

/-- If the faults become less likely, so do the options of the channel. -/
private theorem Acts.weaker {l : List Fault} {c : Channel} (h : Acts names X Z R l c) {r : Rat} {den' den : Nat}
    {l' : List Fault} (hl : Fault.Below r den' den l' l) :
    ∃ c', Acts names X Z R l' c' ∧ (LerProof.mass c' : Rat) / den' ≤ r * ((LerProof.mass c : Rat) / den) ∧
      ∀ i, (share i c' : Rat) / den' ≤ r * ((share i c : Rat) / den) := by
  have zero : ((0 : Nat) : Rat) / den' ≤ r * (((0 : Nat) : Rat) / den) := by
    rw [show ((0 : Nat) : Rat) = 0 from rfl, Rat.div_def, Rat.div_def]; grind
  induction h generalizing l' with
  | nil =>
    cases l' with
    | nil => exact ⟨[], .nil, zero, fun _ => zero⟩
    | cons a l' => exact False.elim hl
  | @cons a l e c h _ ih =>
    cases l' with
    | nil => exact False.elim hl
    | cons a' l' =>
      obtain ⟨⟨hx, hz, hm, hp⟩, hl⟩ := hl
      obtain ⟨c', hc, mass_le, share_le⟩ := ih hl
      have same : effect X Z R a' = effect X Z R a := by simp only [effect, hx, hz, hm]
      refine ⟨(a'.p, e) :: c', .cons (same ▸ h) hc, ?_, fun i => ?_⟩
      · rw [LerProof.mass, LerProof.mass, part_add, part_add]; grind
      · rw [share, share, part_add, part_add]
        have := share_le i
        split <;> grind

end

/-! ## The operations after a point of the circuit -/

/-- The channels `cs'` do what the noise of `ops'` does, seen through `view`.  The comparison may start from any choice `y`
that agrees with the frame `s`. -/
private def Covers (den' : Nat) (view : (Nat → Bool) → Nat) (names : List Nat) (ops' : List Op) (cs' : List Channel) :
    Prop :=
  ∀ {f : PauliFrame → Rat} {g : Nat → Rat}, (∀ s, f s ≤ g (view s.m)) →
    ∀ u s y, view (finish ops' s).m = u ^^^ pick names y →
      outcome den' f ops' s ≤ flipped den' (fun y => g (u ^^^ pick names y)) cs' y

/-- The mark of a set of results is the option that does what is seen of them. -/
def Reads (view : (Nat → Bool) → Nat) (names : List Nat) (mark : (Nat → Bool) → Option Nat) : Prop :=
  view PauliFrame.none.m = 0 ∧ ∀ m e, Does names (view m) e → mark m = e

/-- What is known about the operations after some point of the circuit: `X`, `Z` and `R` are the derivatives there, and
the noise acts like the channels `cs`.  If the noise becomes weaker, so do the channels.  They are those of the
operations. -/
structure Tail (den : Nat) (view : (Nat → Bool) → Nat) (names : List Nat) (R : Nat → Nat) (ops : List Op) (X Z : Nat → Nat)
    (cs : List Channel) : Prop where
  tracks : Tracks (fun s => view (finish ops s).m) X Z R
  mass_le : ∀ c ∈ cs, mass c ≤ den
  length_le : cs.length ≤ ops.length
  outside : ∀ i, names.length ≤ i → load i cs = 0
  private le : ∀ {r : Rat} {den' : Nat} {ops' : List Op}, 0 ≤ r → r ≤ 1 → 0 < den → 0 < den' → Op.Below r den' den ops' ops →
    ∃ cs', (∀ c ∈ cs', mass c ≤ den') ∧ (∀ i, (load i cs' : Rat) / den' ≤ r * ((load i cs : Rat) / den)) ∧
      (∀ l, .noise l ∈ ops' → (l.map Fault.p).sum ≤ den') ∧ (∀ s, finish ops' s = finish ops s) ∧
      Covers den' view names ops' cs' ∧ ∀ mark, Reads view names mark → cs' = channels mark ops'

section
variable {den : Nat} {view : (Nat → Bool) → Nat} {names : List Nat} {R : Nat → Nat} {ops : List Op} {X Z : Nat → Nat}
  {cs : List Channel}

/-- At the end of the circuit there are no derivatives and no channels. -/
theorem Tail.nil (hv : Views R view) : Tail den view names R [] (fun _ => 0) (fun _ => 0) [] where
  tracks := ⟨fun _ _ => (Nat.xor_zero _).symm, fun _ _ => (Nat.xor_zero _).symm, fun s => hv s.m⟩
  mass_le := by simp
  length_le := Nat.le_refl 0
  outside _ _ := rfl
  le {r den' ops'} _ _ _ _ h := by
    cases ops' with
    | cons op _ => cases op <;> exact False.elim h
    | nil =>
      refine ⟨[], by simp, fun i => ?_, by simp, fun _ => rfl, fun {_ g} hf u s y hy => ?_, fun _ _ => rfl⟩
      · rw [load, show ((0 : Nat) : Rat) = 0 from rfl, Rat.div_def, Rat.div_def]; grind
      · show _ ≤ g (u ^^^ pick names y)
        exact hy ▸ hf s

/-- A gate changes only the derivatives. -/
theorem Tail.gate (h : Tail den view names R ops X Z cs) {op : Op} (hop : ∀ l, op ≠ .noise l) :
    Tail den view names R (op :: ops) (bitsBefore X Z R op) (phasesBefore X Z op) cs where
  tracks := h.tracks.before op
  mass_le := h.mass_le
  length_le := Nat.le_succ_of_le h.length_le
  outside := h.outside
  le {r den' ops'} h₀ h₁ pos pos' weak := by
    obtain ⟨rest, rfl, others⟩ := below_gate hop weak
    obtain ⟨cs', masses, loads, proper, fin, covers, known⟩ := h.le h₀ h₁ pos pos' others
    refine ⟨cs', masses, loads, fun l hl => proper l ((List.mem_cons.1 hl).resolve_left fun e => hop l e.symm),
      fun s => fin (op.spread s), fun {f g} hf u s y hy => ?_, fun mark reads => ?_⟩
    rotate_left
    · rw [known mark reads]; cases op <;> first | rfl | exact absurd rfl (hop _)
    have : outcome den' f (op :: rest) s = outcome den' f rest (op.spread s) := by
      cases op <;> first | rfl | exact absurd rfl (hop _)
    exact this ▸ covers hf u (op.spread s) y hy

/-- A noisy operation adds a channel. -/
theorem Tail.noise (h : Tail den view names R ops X Z cs) {l : List Fault} {c : Channel} (hc : Acts names X Z R l c)
    (hm : mass c ≤ den) : Tail den view names R (.noise l :: ops) X Z (c :: cs) where
  tracks := h.tracks
  mass_le := List.forall_mem_cons.2 ⟨hm, h.mass_le⟩
  length_le := Nat.succ_le_succ h.length_le
  outside i hi := by rw [load, hc.outside hi, h.outside i hi]
  le {r den' ops'} h₀ h₁ pos pos' weak := by
    obtain ⟨l', rest, rfl, faults, others⟩ := below_noise weak
    obtain ⟨cs', masses, loads, proper, fin, covers, known⟩ := h.le h₀ h₁ pos pos' others
    obtain ⟨c', acts, mass_le, share_le⟩ := hc.weaker faults
    have hd : (0 : Rat) < den' := by exact_mod_cast pos'
    have small : (LerProof.mass c' : Rat) / den' ≤ 1 := by
      have := ratio_unit pos hm
      have := Rat.mul_le_mul_of_nonneg_right h₁ this.1
      grind
    have whole : LerProof.mass c' ≤ den' := by
      have := Rat.mul_le_mul_of_nonneg_right small (Rat.le_of_lt hd)
      rw [Rat.div_mul_cancel (Rat.ne_of_gt hd), Rat.one_mul] at this
      exact_mod_cast this
    refine ⟨c' :: cs', List.forall_mem_cons.2 ⟨whole, masses⟩, fun i => ?_, fun k hk => ?_, fin,
      fun {f g} hf u s y hy => ?_, fun mark reads => ?_⟩
    · rw [load, load, part_add, part_add]
      have := loads i; have := share_le i; grind
    · rcases List.mem_cons.1 hk with e | hk
      · cases e; exact acts.mass ▸ whole
      · exact proper k hk
    · have hy : view (finish rest s).m = u ^^^ pick names y := hy
      exact acts.le (covers hf u s y hy)
        (fun a _ he => covers hf u (s.hit a) _ (by
          have := h.tracks.hit s a
          simp only [← fin] at this
          rw [this, hy, he.flips, Nat.xor_assoc])) small
    · rw [channels, ← known mark reads, ← acts.marks fun a e he => reads.2 _ e ?_]
      have := h.tracks.hit .none a
      simp only [← fin] at this
      rwa [this, finish_none, reads.1, Nat.zero_xor]

end

/-! ## The whole circuit -/

/-- A coupling whose channels are known: `cs` are the noisy operations of the circuit, seen from the marks. -/
structure Coupled (C : Circuit) (Shows : Nat → Nat → Choice → Prop) (price : Nat → Rat) (cs : List Channel) : Prop where
  proper : C.Proper
  exclusive : Exclusive C.den cs
  priced : ∀ i, (load i cs : Rat) / C.den ≤ price i
  event_le : ∀ {A : Nat → Nat → Prop} {B : Choice → Prop}, (∀ s l y, Shows s l y → A s l → B y) →
    C.expect (fun s l => ind (A s l)) ≤ flipped C.den (fun y => ind (B y)) cs quiet

section
variable {Ci : Circuit} {view : (Nat → Bool) → Nat} {names : List Nat} {X Z R : Nat → Nat} {cs : List Channel}
  (h : Tail Ci.den view names R Ci.ops X Z cs) (start : view PauliFrame.none.m = 0) (pos : 0 < Ci.den) {r : Rat}
  (h₀ : 0 ≤ r) (h₁ : r ≤ 1) {Ci' : Circuit} (below : Ci'.Below r Ci) {price : Nat → Rat}
  (paid : ∀ i, r * ((load i cs : Rat) / Ci.den) ≤ price i)
include h start pos h₀ h₁ below paid

/-- A run goes with the marks whose sets, taken together, are what is seen in the run. -/
private theorem Tail.exists_coupled : ∃ cs', Coupled Ci' (fun s l y =>
    ∃ m, view m = pick names y ∧ s = parities m Ci.detectors ∧ l = parities m Ci.observables) price cs' ∧
    ∀ mark, Reads view names mark → cs' = channels mark Ci'.ops := by
  obtain ⟨cs', masses, loads, proper, -, covers, known⟩ := h.le h₀ h₁ pos below.den below.ops
  refine ⟨cs', ⟨⟨below.den, proper⟩, ⟨below.den, masses⟩, fun i => Rat.le_trans (loads i) (paid i), fun {A B} hAB => ?_⟩,
    known⟩
  rw [Circuit.expect, below.detectors, below.observables]
  have := covers (g := fun v => ind (∃ m, view m = v ∧ A (parities m Ci.detectors) (parities m Ci.observables)))
    (fun s => ind_mono fun a => ⟨s.m, rfl, a⟩) 0 .none quiet (by rw [finish_none, start, pick_quiet]; rfl)
  simp only [Nat.zero_xor] at this
  refine Rat.le_trans this (flipped_mono ⟨below.den, masses⟩ (fun y => ind_mono ?_) quiet)
  rintro ⟨m, seen, a⟩
  exact hAB _ _ y ⟨m, seen, rfl, rfl⟩ a

/-- **What a backward pass is good for.**  If the noise of the circuit `Ci` acts like the channels `cs`, a run goes with
the marks whose sets, taken together, are what is seen in the run.  This also holds for a circuit `Ci'` with weaker
noise, and the marks become cheaper with the noise. -/
theorem Tail.coupling :
    Ci'.Coupling (fun s l y => ∃ m, view m = pick names y ∧ s = parities m Ci.detectors ∧ l = parities m Ci.observables)
      price :=
  have ⟨cs', c, _⟩ := h.exists_coupled start pos h₀ h₁ below paid
  ⟨c.proper, cs', c.exclusive, c.priced, c.event_le⟩

/-- The same, with the channels of the circuit itself. -/
theorem Tail.coupled {mark : (Nat → Bool) → Option Nat} (reads : Reads view names mark) :
    Coupled Ci' (fun s l y => ∃ m, view m = pick names y ∧ s = parities m Ci.detectors ∧ l = parities m Ci.observables)
      price (channels mark Ci'.ops) :=
  have ⟨_, c, known⟩ := h.exists_coupled start pos h₀ h₁ below paid
  known mark reads ▸ c

end

end LerProof.Track
