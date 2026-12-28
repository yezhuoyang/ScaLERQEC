import LerProof.Extract
import LerProof.Channel
/-!
# Soundness of the backward pass

`X` and `Z` hold derivatives: lane `q` of `X` is what changes at the end of the circuit if one more bit flip of qubit `q`
is inserted here.  This makes every step of the pass a local fact about one operation.  The result is that the noise of
the circuit acts on the followed detectors like a list of channels on the edges of the matching graph, and that the
accounts are the loads of these channels.
-/
namespace LerProof.Sweep
open DecoderProof
open Tables (cut)
variable {W : Sweep}

/-- `view` reads the followed detectors from the results: inverting result `i` changes it by lane `i` of `W.results`. -/
def Views (W : Sweep) (view : (Nat → Bool) → Nat) : Prop :=
  ∀ m i, view (invert m [i]) = view m ^^^ lane W.K W.results i

/-- `names` lists what the edges flip. -/
def Named (W : Sweep) (names : List Nat) : Prop := ∀ i, W.edges.get i ≠ 0 → names[i]? = some (W.edges.get i)

/-- The frame at the end if no further fault occurs. -/
def finish (ops : List Op) (s : PauliFrame) : PauliFrame := ops.foldl (fun s op => op.spread s) s

/-- Without faults there is no difference. -/
theorem finish_none (ops : List Op) : finish ops .none = .none := by
  induction ops with
  | nil => rfl
  | cons op ops ih =>
    have : op.spread .none = .none := by cases op <;> simp [Op.spread, PauliFrame.none]
    rw [finish, List.foldl_cons, this]; exact ih

/-- The noisy operations as channels.  Each fault has its probability, and its mark is that of the results which it inverts
if no other fault occurs. -/
def noisy (mark : (Nat → Bool) → Option Nat) : List Op → List Channel
  | [] => []
  | .noise l :: ops => (l.map fun a => (a.p, mark (finish ops (PauliFrame.none.hit a)).m)) :: noisy mark ops
  | _ :: ops => noisy mark ops

/-- The mark of a set of results is the one option that does to the edges what is seen of these results. -/
def Tells (view : (Nat → Bool) → Nat) (names : List Nat) (mark : (Nat → Bool) → Option Nat) : Prop :=
  view PauliFrame.none.m = 0 ∧ ∀ m e, (∀ i, e = some i → i < names.length) →
    (∀ y, pick names (toggle y e) = pick names y ^^^ view m) → mark m = e

/-! ## Weaker noise -/

/-- An operation without noise stays as it is. -/
theorem below_gate {r : Rat} {den' den : Nat} {op : Op} (hop : ∀ l, op ≠ .noise l) {ops' ops : List Op}
    (h : Op.Below r den' den ops' (op :: ops)) : ∃ rest, ops' = op :: rest ∧ Op.Below r den' den rest ops := by
  cases ops' with
  | nil => cases op <;> exact False.elim h
  | cons op' rest =>
    cases op with
    | noise l => exact absurd rfl (hop l)
    | _ => cases op' <;> exact ⟨rest, by rw [← h.1], h.2⟩

/-- A noisy operation stays a noisy operation. -/
theorem below_noise {r : Rat} {den' den : Nat} {l : List Fault} {ops' ops : List Op}
    (h : Op.Below r den' den ops' (.noise l :: ops)) :
    ∃ l' rest, ops' = .noise l' :: rest ∧ Fault.Below r den' den l' l ∧ Op.Below r den' den rest ops := by
  cases ops' with
  | nil => exact False.elim h
  | cons op' rest =>
    cases op' with
    | noise l' => exact ⟨l', rest, rfl, h.1, h.2⟩
    | _ => exact absurd h.1 nofun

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

/-- Lanes of an XOR. -/
theorem lane_xor (k x y j : Nat) : lane k (x ^^^ y) j = lane k x j ^^^ lane k y j := by
  apply Nat.eq_of_testBit_eq; intro i
  simp only [testBit_lane, Nat.testBit_xor, Bool.and_xor_distrib_left]

/-- Lanes after lane `l` of `y` was added to lane `j` of `x`. -/
private theorem lane_mix (K x y j l i : Nat) :
    lane K (mix K x j (cut K y l)) i = lane K x i ^^^ if i = j then lane K y l else 0 := by
  show lane K (x ^^^ lane K y l <<< (K * j)) i = _
  rw [lane_xor, lane_single (lane_lt K y l)]

/-- An empty list adds nothing. -/
private theorem gather_nil (K x v : Nat) : gather K x v [] = v := rfl

/-- A list adds its first lane and the others. -/
private theorem gather_cons (K x v j : Nat) (l : List Nat) :
    gather K x v (j :: l) = lane K x j ^^^ gather K x v l := rfl

/-- `X` and `Z` hold the derivatives of `V`: what one more flip of a qubit changes. -/
structure Tracks (W : Sweep) (V : PauliFrame → Nat) (X Z : Nat) : Prop where
  x : ∀ s j, V (s.hit ⟨0, [j], [], []⟩) = V s ^^^ lane W.K X j
  z : ∀ s j, V (s.hit ⟨0, [], [j], []⟩) = V s ^^^ lane W.K Z j
  m : ∀ s i, V (s.hit ⟨0, [], [], [i]⟩) = V s ^^^ lane W.K W.results i

/-- Invert the listed entries one by one. -/
private theorem gather_invert {K Y : Nat} {F : (Nat → Bool) → Nat} (h : ∀ f q, F (invert f [q]) = F f ^^^ lane K Y q)
    {f : Nat → Bool} {u v : Nat} (hf : F f = u ^^^ v) (l : List Nat) : F (invert f l) = u ^^^ gather K Y v l := by
  induction l with
  | nil => exact hf
  | cons q l ih =>
    have := h (invert f l) q
    rwa [ih, Nat.xor_assoc, Nat.xor_comm (gather K Y v l)] at this

/-- The effect of a fault is made up of the derivatives. -/
theorem Tracks.hit {V : PauliFrame → Nat} {X Z : Nat} (h : Tracks W V X Z) (s : PauliFrame) (a : Fault) :
    V (s.hit a) = V s ^^^ W.effect X Z a :=
  have m := gather_invert (F := (V ⟨s.x, s.z, ·⟩)) (h.m ⟨_, _, ·⟩) (Nat.xor_zero _).symm a.m
  have z := gather_invert (F := (V ⟨s.x, ·, invert s.m a.m⟩)) (h.z ⟨_, ·, _⟩) m a.z
  gather_invert (F := (V ⟨·, invert s.z a.z, invert s.m a.m⟩)) (h.x ⟨·, _, _⟩) z a.x

/-- The derivatives before an operation, from those after it. -/
private theorem Tracks.back {V : PauliFrame → Nat} {X Z X' Z' : Nat} (h : Tracks W V X Z) (op : Op)
    (hX : ∀ j, lane W.K X' j = W.effect X Z (bitFlip op j)) (hZ : ∀ j, lane W.K Z' j = W.effect X Z (phaseFlip op j)) :
    Tracks W (fun s => V (op.spread s)) X' Z' where
  x s j := by rw [spread_bit, h.hit, hX]
  z s j := by rw [spread_phase, h.hit, hZ]
  m s i := by rw [spread_result, h.m]

/-- One gate, backwards. -/
theorem Tracks.gate {V : PauliFrame → Nat} {X Z den A : Nat} {op : Op} {hints : List Nat}
    {k : Nat → Nat → List Nat → Nat → Bool} (h : Tracks W V X Z) (hop : ∀ l, op ≠ .noise l)
    (hb : W.back den op X Z hints A k = true) :
    ∃ X' Z', Tracks W (fun s => V (op.spread s)) X' Z' ∧ k X' Z' hints A = true := by
  have add q : Nat.xor (cut W.K X q) (cut W.K Z q) = cut W.K (X ^^^ Z) q := (lane_xor ..).symm
  cases op with
  | noise l => exact absurd rfl (hop l)
  | CZ a b =>
    have hb : cond (Nat.beq a b) false (k (mix W.K (mix W.K X a (cut W.K Z b)) b (cut W.K Z a)) Z hints A) = true := hb
    cases e : Nat.beq a b <;> rw [e] at hb
    · have := Nat.ne_of_beq_eq_false e
      refine ⟨_, _, h.back _ (fun j => ?_) (fun j => ?_), hb⟩ <;>
        simp only [lane_mix, effect, bitFlip, phaseFlip] <;> grind [gather_nil, gather_cons, lane_xor]
    · cases hb
  | _ =>
    refine ⟨_, _, h.back _ (fun j => ?_) (fun j => ?_), hb⟩ <;>
      simp only [add, lane_mix, effect, bitFlip, phaseFlip] <;> grind [gather_nil, gather_cons, lane_xor]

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

/-- Option `e` does to the edges what the fault `a` does to the followed detectors. -/
private def Matches (W : Sweep) (names : List Nat) (X Z : Nat) (a : Fault) (e : Option Nat) : Prop :=
  (∀ i, e = some i → i < names.length) ∧ ∀ y, pick names (toggle y e) = pick names y ^^^ W.effect X Z a

/-- The channel does to the edges what the faults do to the followed detectors. -/
private inductive Acts (W : Sweep) (names : List Nat) (X Z : Nat) : List Fault → Channel → Prop
  | nil : Acts W names X Z [] []
  | cons {a : Fault} {l : List Fault} {e : Option Nat} {c : Channel} (h : Matches W names X Z a e)
      (rest : Acts W names X Z l c) : Acts W names X Z (a :: l) ((a.p, e) :: c)

section
variable {names : List Nat} {X Z : Nat}

/-- A channel flips only edges with a name. -/
private theorem Acts.outside {l : List Fault} {c : Channel} (h : Acts W names X Z l c) {i : Nat}
    (hi : names.length ≤ i) : share i c = 0 := by
  induction h with
  | nil => rfl
  | cons h _ ih => rw [share, ih, if_neg fun e => Nat.not_lt.2 hi (h.1 i e)]

/-- Compare the expected values after one operation, case by case. -/
private theorem Acts.le {l : List Fault} {c : Channel} (h : Acts W names X Z l c) {den : Nat} (h0 : 0 < den)
    {f : PauliFrame → Rat} {g : Choice → Rat} {s : PauliFrame} {y : Choice} (hs : f s ≤ g y)
    (hf : ∀ a e, Matches W names X Z a e → f (s.hit a) ≤ g (toggle y e)) {rest : Rat}
    (hr : (mass c : Rat) / den ≤ rest) : oneOf den f s l rest ≤ oneEdge den g y c rest := by
  have pos (p : Nat) : 0 ≤ (p : Rat) / den :=
    Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (Rat.inv_pos.2 (by exact_mod_cast h0)))
  induction h generalizing rest with
  | nil => exact Rat.mul_le_mul_of_nonneg_left hs (Rat.le_trans (pos 0) hr)
  | @cons a l e c h _ ih =>
    have first := Rat.mul_le_mul_of_nonneg_left (hf a e h) (pos a.p)
    have others := ih (rest := rest - (a.p : Rat) / den) (by rw [mass, Rat.natCast_add] at hr; grind)
    exact Rat.le_trans (Rat.add_le_add_right.2 first) (Rat.add_le_add_left.2 others)

/-- The channel has the total probability of the faults. -/
private theorem Acts.mass {l : List Fault} {c : Channel} (h : Acts W names X Z l c) : mass c = (l.map Fault.p).sum := by
  induction h with
  | nil => rfl
  | cons _ _ ih => rw [LerProof.mass, ih, List.map_cons, List.sum_cons]

/-- If it is known what the options do, the channel is known. -/
private theorem Acts.marks {l : List Fault} {c : Channel} (h : Acts W names X Z l c) {mark : Fault → Option Nat}
    (known : ∀ a e, Matches W names X Z a e → mark a = e) : c = l.map fun a => (a.p, mark a) := by
  induction h with
  | nil => rfl
  | cons h _ ih => rw [List.map_cons, known _ _ h, ← ih]

/-- A fraction of a sum. -/
private theorem part_add (p q den : Nat) : ((p + q : Nat) : Rat) / den = (p : Rat) / den + (q : Rat) / den := by
  rw [Rat.natCast_add]; grind

/-- If the faults become less likely, so do the options of the channel. -/
private theorem Acts.weaker {l : List Fault} {c : Channel} (h : Acts W names X Z l c) {r : Rat} {den' den : Nat}
    {l' : List Fault} (hl : Fault.Below r den' den l' l) :
    ∃ c', Acts W names X Z l' c' ∧ (LerProof.mass c' : Rat) / den' ≤ r * ((LerProof.mass c : Rat) / den) ∧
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
      have effect : W.effect X Z a' = W.effect X Z a := by simp only [Sweep.effect, hx, hz, hm]
      refine ⟨(a'.p, e) :: c', .cons ⟨h.1, effect ▸ h.2⟩ hc, ?_, fun i => ?_⟩
      · rw [LerProof.mass, LerProof.mass, part_add, part_add]; grind
      · rw [share, share, part_add, part_add]
        have := share_le i
        split <;> grind

/-! ## Accounts -/

/-- The loads of the channels as one number. -/
private def owed (W : Sweep) (n : Nat) (cs : List Channel) : Nat := tot n fun i => load i cs * 2 ^ (W.w * i)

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

/-- No faults, no change. -/
private theorem book_nil (k : List Nat → Nat → Bool) (hints : List Nat) (A left : Nat) :
    W.book X Z k [] hints A left = k hints A := by
  show cond (Nat.ble 0 A) (k hints A) false = _
  rw [Nat.ble_eq_true_of_le (Nat.zero_le A), cond_true]

/-- The first fault flips nothing, or the edge that the first hint names. -/
private theorem book_cons (hN : W.Named names) {k : List Nat → Nat → Bool} {a : Fault} {l : List Fault}
    {hints : List Nat} {A left : Nat} (h : W.book X Z k (a :: l) hints A left = true) :
    a.p ≤ left ∧ ∃ e hints', Matches W names X Z a e ∧
      W.book X Z k l hints' (A + e.elim 0 fun i => a.p * 2 ^ (W.w * i)) (left - a.p) = true := by
  have h : cond (Nat.ble a.p left) (cond (Nat.beq (W.effect X Z a) 0) (W.book X Z k l hints A (left - a.p))
      (List.rec false (fun i hints _ => cond (Nat.beq (W.edges.get i) (W.effect X Z a))
        (W.book X Z k l hints (A + a.p <<< (W.w * i)) (left - a.p)) false) hints)) false = true := h
  cases hp : Nat.ble a.p left <;> rw [hp] at h
  · cases h
  refine ⟨Nat.le_of_ble_eq_true hp, ?_⟩
  cases h0 : Nat.beq (W.effect X Z a) 0 <;> rw [h0] at h
  · cases hints with
    | nil => cases h
    | cons i hints =>
      simp only [cond_true, cond_false] at h
      cases hi : Nat.beq (W.edges.get i) (W.effect X Z a) <;> rw [hi] at h
      · cases h
      have hi := Nat.eq_of_beq_eq_true hi
      have name := hN i (hi ▸ Nat.ne_of_beq_eq_false h0)
      refine ⟨some i, hints, ⟨fun j hj => ?_, fun y => hi ▸ pick_toggle name y⟩, ?_⟩
      · cases hj; exact (List.getElem?_eq_some_iff.1 name).1
      · rwa [cond_true, Nat.shiftLeft_eq] at h
  · have same y : pick names (toggle y none) = pick names y ^^^ W.effect X Z a := by
      rw [Nat.eq_of_beq_eq_true h0]; exact (Nat.xor_zero _).symm
    exact ⟨none, hints, ⟨nofun, same⟩, h⟩

/-- The faults of one operation form a channel, and they are booked as its shares. -/
private theorem book_sound (hN : W.Named names) (cs : List Channel) {k : List Nat → Nat → Bool} {l : List Fault}
    {hints : List Nat} {A left : Nat} (h : W.book X Z k l hints A left = true) :
    ∃ c hints' A', Acts W names X Z l c ∧ mass c ≤ left ∧
      A' + owed W names.length cs = A + owed W names.length (c :: cs) ∧ k hints' A' = true := by
  induction l generalizing hints A left with
  | nil =>
    rw [book_nil] at h
    exact ⟨[], hints, A, .nil, Nat.zero_le _, by simp only [owed, load, share, Nat.zero_add], h⟩
  | cons a l ih =>
    obtain ⟨hp, e, hints₁, he, h⟩ := book_cons hN h
    obtain ⟨c, hints', A', hc, hm, ht, h⟩ := ih h
    refine ⟨(a.p, e) :: c, hints', A', .cons he hc, by rw [mass]; omega, ?_, h⟩
    rw [ht, Nat.add_assoc]
    simp only [owed, load, share, Nat.add_assoc, tot_due he.1]

end

/-! ## The operations after a point of the circuit -/

/-- The channels `cs'` do what the noise of `ops'` does, seen through `view`.  The comparison may start from any choice `y`
that agrees with the frame `s`. -/
private def Covers (den' : Nat) (view : (Nat → Bool) → Nat) (names : List Nat) (ops' : List Op) (cs' : List Channel) : Prop :=
  ∀ {f : PauliFrame → Rat} {g : Nat → Rat}, (∀ s, f s ≤ g (view s.m)) →
    ∀ u s y, view (finish ops' s).m = u ^^^ pick names y →
      outcome den' f ops' s ≤ flipped den' (fun y => g (u ^^^ pick names y)) cs' y

/-- What is known about the operations after some point of the circuit: `X` and `Z` are the derivatives there, and the
noise acts like the channels `cs`.  If the noise becomes weaker, so do the channels.  They are those of the operations
(`noisy`), if the marks can be read off from the results. -/
private structure Tail (W : Sweep) (den : Nat) (view : (Nat → Bool) → Nat) (names : List Nat) (ops : List Op)
    (X Z : Nat) (cs : List Channel) : Prop where
  tracks : Tracks W (fun s => view (finish ops s).m) X Z
  mass_le : ∀ c ∈ cs, mass c ≤ den
  proper : ∀ l, .noise l ∈ ops → (l.map Fault.p).sum ≤ den
  length_le : cs.length ≤ ops.length
  outside : ∀ i, names.length ≤ i → load i cs = 0
  le : ∀ {r : Rat} {den' : Nat} {ops' : List Op}, 0 ≤ r → r ≤ 1 → 0 < den → 0 < den' → Op.Below r den' den ops' ops →
    ∃ cs', (∀ c ∈ cs', mass c ≤ den') ∧ (∀ i, (load i cs' : Rat) / den' ≤ r * ((load i cs : Rat) / den)) ∧
      (∀ l, .noise l ∈ ops' → (l.map Fault.p).sum ≤ den') ∧ (∀ s, finish ops' s = finish ops s) ∧
      Covers den' view names ops' cs' ∧ ∀ mark, Tells view names mark → cs' = noisy mark ops'

section
variable {den : Nat} {view : (Nat → Bool) → Nat} {names : List Nat} {ops : List Op} {X Z : Nat} {cs : List Channel}

/-- At the end of the circuit there are no derivatives and no channels. -/
private theorem Tail.nil (hv : W.Views view) : Tail W den view names [] 0 0 [] where
  tracks :=
    have zero s j : view s = view s ^^^ lane W.K 0 j := by simp [lane]
    ⟨fun s => zero s.m, fun s => zero s.m, fun s => hv s.m⟩
  mass_le := by simp
  proper := by simp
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
private theorem Tail.gate (h : Tail W den view names ops X Z cs) {op : Op} (hop : ∀ l, op ≠ .noise l) {X' Z' : Nat}
    (ht : Tracks W (fun s => view (finish ops (op.spread s)).m) X' Z') :
    Tail W den view names (op :: ops) X' Z' cs where
  tracks := ht
  mass_le := h.mass_le
  proper l hl := h.proper l ((List.mem_cons.1 hl).resolve_left fun e => hop l e.symm)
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
private theorem Tail.noise (h : Tail W den view names ops X Z cs) {l : List Fault} {c : Channel}
    (hc : Acts W names X Z l c) (hm : mass c ≤ den) : Tail W den view names (.noise l :: ops) X Z (c :: cs) where
  tracks := h.tracks
  mass_le := List.forall_mem_cons.2 ⟨hm, h.mass_le⟩
  proper k hk := by
    rcases List.mem_cons.1 hk with e | hk
    · cases e; exact hc.mass ▸ hm
    · exact h.proper k hk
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
      exact acts.le pos' (covers hf u s y hy)
        (fun a _ he => covers hf u (s.hit a) _ (by
          have := h.tracks.hit s a
          simp only [← fin] at this
          rw [this, hy, he.2, Nat.xor_assoc])) small
    · rw [noisy, ← known mark reads, ← acts.marks fun a e he => reads.2 _ e he.1 ?_]
      have := h.tracks.hit .none a
      simp only [← fin] at this
      rw [finish_none, reads.1, Nat.zero_xor] at this
      rw [this]; exact he.2

/-- One operation, backwards. -/
private theorem Tail.back (h : Tail W den view names ops X Z cs) (hN : W.Named names) {op : Op} {hints : List Nat}
    {A : Nat} {k : Nat → Nat → List Nat → Nat → Bool} (hb : W.back den op X Z hints A k = true) :
    ∃ X' Z' cs' hints' A', Tail W den view names (op :: ops) X' Z' cs' ∧
      A' + owed W names.length cs = A + owed W names.length cs' ∧ k X' Z' hints' A' = true := by
  by_cases hop : ∀ l, op ≠ .noise l
  · obtain ⟨X', Z', ht, hb⟩ := h.tracks.gate hop hb
    exact ⟨X', Z', cs, hints, A, h.gate hop ht, rfl, hb⟩
  · obtain ⟨l, rfl⟩ : ∃ l, op = .noise l := by simpa using hop
    obtain ⟨c, hints', A', hc, hm, ht, hb⟩ := book_sound hN cs hb
    exact ⟨X, Z, c :: cs, hints', A', h.noise hc hm, ht, hb⟩

/-- Some operations, backwards. -/
private theorem Tail.sweep (h : Tail W den view names ops X Z cs) (hN : W.Named names) {ops' : List Op}
    {hints : List Nat} {A : Nat} {k : Nat → Nat → List Nat → Nat → Bool}
    (hb : W.sweep den ops' X Z hints A k = true) :
    ∃ X' Z' cs' hints' A', Tail W den view names (ops' ++ ops) X' Z' cs' ∧
      A' + owed W names.length cs = A + owed W names.length cs' ∧ k X' Z' hints' A' = true := by
  induction ops' generalizing k with
  | nil => exact ⟨X, Z, cs, hints, A, h, rfl, hb⟩
  | cons op ops' ih =>
    obtain ⟨X₁, Z₁, cs₁, hints₁, A₁, h₁, e₁, hb₁⟩ := ih hb
    obtain ⟨X₂, Z₂, cs₂, hints₂, A₂, h₂, e₂, hb₂⟩ := h₁.back hN hb₁
    exact ⟨X₂, Z₂, cs₂, hints₂, A₂, h₂, by omega, hb₂⟩

/-- All stretches, backwards.  The accounts hold the loads. -/
private theorem Stretches.tail {n : Nat} {accs : List Nat} (h : W.Stretches den ops X Z accs n) (hv : W.Views view)
    (hN : W.Named names) :
    ∃ cs, Tail W den view names ops X Z cs ∧ accs.sum = owed W names.length cs ∧ ops.length ≤ n := by
  induction h with
  | done =>
    have zero : owed W names.length [] ≤ names.length * 0 := tot_le_mul fun i _ => by simp [load]
    exact ⟨[], .nil hv, (Nat.le_zero.1 zero).symm, Nat.le_refl 0⟩
  | more h _ ih =>
    obtain ⟨cs, ht, hs, hn⟩ := ih
    simp only [stretchOk, Bool.and_eq_true, Nat.ble_eq] at h
    obtain ⟨X₁, Z₁, cs', _, A, ht', e, hk⟩ := ht.sweep hN h.2
    simp only [Bool.and_eq_true, Nat.beq_eq] at hk
    obtain ⟨⟨rfl, rfl⟩, rfl⟩ := hk
    refine ⟨cs', ht', ?_, ?_⟩
    · rw [List.sum_cons, hs, e, Nat.zero_add]
    · rw [List.length_append]; exact Nat.add_le_add h.1 hn

end

/-- What the backward pass establishes: the noise acts like some channels, and if the noise becomes weaker, so do they. -/
theorem Stretches.sound {den : Nat} {ops : List Op} {X Z n : Nat} {accs : List Nat} (h : W.Stretches den ops X Z accs n)
    {view : (Nat → Bool) → Nat} (hv : W.Views view) (start : view PauliFrame.none.m = 0) {names : List Nat}
    (hN : W.Named names) (pos : 0 < den) :
    ∃ cs : List Channel, (∀ c ∈ cs, mass c ≤ den) ∧ cs.length ≤ n ∧
      accs.sum = tot names.length (fun i => load i cs * 2 ^ (W.w * i)) ∧ (∀ i, names.length ≤ i → load i cs = 0) ∧
      ∀ {r : Rat} {den' : Nat} {ops' : List Op}, 0 ≤ r → r ≤ 1 → 0 < den' → Op.Below r den' den ops' ops →
        ∃ cs', Exclusive den' cs' ∧ (∀ i, (load i cs' : Rat) / den' ≤ r * ((load i cs : Rat) / den)) ∧
          (∀ l, .noise l ∈ ops' → (l.map Fault.p).sum ≤ den') ∧
          ∀ {f : PauliFrame → Rat} {g : Nat → Rat}, (∀ s, f s ≤ g (view s.m)) →
            outcome den' f ops' .none ≤ flipped den' (fun y => g (pick names y)) cs' quiet := by
  obtain ⟨cs, h, hs, hn⟩ := h.tail hv hN
  refine ⟨cs, h.mass_le, Nat.le_trans h.length_le hn, hs, h.outside, fun h₀ h₁ pos' below => ?_⟩
  obtain ⟨cs', masses, loads, proper, -, covers, -⟩ := h.le h₀ h₁ pos pos' below
  refine ⟨cs', ⟨pos', masses⟩, loads, proper, fun {f g} hf => ?_⟩
  have := covers hf 0 .none quiet (by rw [finish_none, start, pick_quiet]; rfl)
  simpa only [Nat.zero_xor] using this

/-! ## The exact law

The comparisons above are inequalities, because they also serve circuits with weaker noise.  For the circuit itself they are
equalities: the expected value of every quantity that is read from the followed detectors is its expected value under the
channels of the noisy operations.  `Booked` says what these channels are, so that later files can find out whether different
operations flip different edges (`SoundLaw`). -/

/-- Option `e` does to the names of the edges what a fault with the effect `v` does: it flips the edge with the name `v`, or
nothing if `v` is zero. -/
def Flips (names : List Nat) (v : Nat) (e : Option Nat) : Prop :=
  (∀ i, e = some i → i < names.length) ∧ ∀ y, pick names (toggle y e) = pick names y ^^^ v

/-- The channel has one option for each fault of the list, in the same order and with the same probability.  The effect of
the fault `a` on the followed detectors is `v a`. -/
inductive Options (names : List Nat) (v : Fault → Nat) : List Fault → Channel → Prop
  | nil : Options names v [] []
  | cons {a : Fault} {l : List Fault} {e : Option Nat} {c : Channel} (h : Flips names (v a) e) (rest : Options names v l c) :
      Options names v (a :: l) ((a.p, e) :: c)

/-- The channels of a list of operations: one for each noisy operation, in the same order.  The effect of a fault is a sum of
derivatives, `W.effect X Z`, where `X` and `Z` belong to the place of the operation. -/
inductive Booked (W : Sweep) (names : List Nat) (den : Nat) : List Op → List Channel → Prop
  | nil : Booked W names den [] []
  | gate {op : Op} {ops : List Op} {cs : List Channel} (hop : ∀ l, op ≠ .noise l) (rest : Booked W names den ops cs) :
      Booked W names den (op :: ops) cs
  | noise {l : List Fault} {ops : List Op} {c : Channel} {cs : List Channel} (X Z : Nat)
      (h : Options names (W.effect X Z) l c) (proper : mass c ≤ den) (rest : Booked W names den ops cs) :
      Booked W names den (.noise l :: ops) (c :: cs)

/-- The options of a channel have at most the total probability one. -/
theorem Booked.mass_le {names : List Nat} {den : Nat} {ops : List Op} {cs : List Channel} (h : Booked W names den ops cs) :
    ∀ c ∈ cs, mass c ≤ den := by
  induction h with
  | nil => simp
  | gate _ _ ih => exact ih
  | noise _ _ _ proper _ ih => exact List.forall_mem_cons.2 ⟨proper, ih⟩

/-- A channel flips only edges with a name. -/
theorem Options.outside {names : List Nat} {v : Fault → Nat} {l : List Fault} {c : Channel} (h : Options names v l c)
    {i : Nat} (hi : names.length ≤ i) : share i c = 0 := by
  induction h with
  | nil => rfl
  | cons h _ ih => rw [share, ih, if_neg fun e => Nat.not_lt.2 hi (h.1 i e)]

theorem Booked.outside {names : List Nat} {den : Nat} {ops : List Op} {cs : List Channel} (h : Booked W names den ops cs)
    {i : Nat} (hi : names.length ≤ i) : load i cs = 0 := by
  induction h with
  | nil => rfl
  | gate _ _ ih => exact ih
  | noise _ _ h _ _ ih => rw [load, ih, h.outside hi]

section
variable {names : List Nat} {X Z : Nat}

private theorem Acts.options {l : List Fault} {c : Channel} (h : Acts W names X Z l c) :
    Options names (W.effect X Z) l c := by
  induction h with
  | nil => exact .nil
  | cons h _ ih => exact .cons h ih

/-- The expected values after one operation are equal if they are equal in each case. -/
private theorem Options.eq {v : Fault → Nat} {l : List Fault} {c : Channel} (h : Options names v l c) {den : Nat}
    {f : PauliFrame → Rat} {g : Choice → Rat} {s : PauliFrame} {y : Choice} (hs : f s = g y)
    (hf : ∀ a e, Flips names (v a) e → f (s.hit a) = g (toggle y e)) (rest : Rat) :
    oneOf den f s l rest = oneEdge den g y c rest := by
  induction h generalizing rest with
  | nil => simp only [oneOf, oneEdge, hs]
  | cons h _ ih => simp only [oneOf, oneEdge, hf _ _ h, ih]

/-- What is known about the operations after some point of the circuit, for the circuit itself: the derivatives, the
channels, and that they give the same expected values. -/
private structure Exact (W : Sweep) (den : Nat) (view : (Nat → Bool) → Nat) (names : List Nat) (ops : List Op)
    (X Z : Nat) (cs : List Channel) : Prop where
  tracks : Tracks W (fun s => view (finish ops s).m) X Z
  booked : Booked W names den ops cs
  length_le : cs.length ≤ ops.length
  eq : ∀ (g : Nat → Rat) (u : Nat) (s : PauliFrame) (y : Choice), view (finish ops s).m = u ^^^ pick names y →
    outcome den (fun s => g (view s.m)) ops s = flipped den (fun y => g (u ^^^ pick names y)) cs y

variable {den : Nat} {view : (Nat → Bool) → Nat} {ops : List Op} {cs : List Channel}

private theorem Exact.nil (hv : W.Views view) : Exact W den view names [] 0 0 [] where
  tracks :=
    have zero s j : view s = view s ^^^ lane W.K 0 j := by simp [lane]
    ⟨fun s => zero s.m, fun s => zero s.m, fun s => hv s.m⟩
  booked := .nil
  length_le := Nat.le_refl 0
  eq g u s y hy := by
    show g (view s.m) = g (u ^^^ pick names y)
    rw [← hy]; rfl

private theorem Exact.gate (h : Exact W den view names ops X Z cs) {op : Op} (hop : ∀ l, op ≠ .noise l) {X' Z' : Nat}
    (ht : Tracks W (fun s => view (finish ops (op.spread s)).m) X' Z') : Exact W den view names (op :: ops) X' Z' cs where
  tracks := ht
  booked := .gate hop h.booked
  length_le := Nat.le_succ_of_le h.length_le
  eq g u s y hy := by
    have : outcome den (fun s => g (view s.m)) (op :: ops) s = outcome den (fun s => g (view s.m)) ops (op.spread s) := by
      cases op <;> first | rfl | exact absurd rfl (hop _)
    rw [this]; exact h.eq g u (op.spread s) y hy

private theorem Exact.noise (h : Exact W den view names ops X Z cs) {l : List Fault} {c : Channel}
    (hc : Acts W names X Z l c) (hm : mass c ≤ den) : Exact W den view names (.noise l :: ops) X Z (c :: cs) where
  tracks := h.tracks
  booked := .noise X Z hc.options hm h.booked
  length_le := Nat.succ_le_succ h.length_le
  eq g u s y hy := by
    have hy : view (finish ops s).m = u ^^^ pick names y := hy
    exact hc.options.eq (h.eq g u s y hy) (fun a e he => h.eq g u (s.hit a) (toggle y e) (by
      have := h.tracks.hit s a
      rw [this, hy, he.2, Nat.xor_assoc])) 1

private theorem Exact.back (h : Exact W den view names ops X Z cs) (hN : W.Named names) {op : Op} {hints : List Nat}
    {A : Nat} {k : Nat → Nat → List Nat → Nat → Bool} (hb : W.back den op X Z hints A k = true) :
    ∃ X' Z' cs' hints' A', Exact W den view names (op :: ops) X' Z' cs' ∧
      A' + owed W names.length cs = A + owed W names.length cs' ∧ k X' Z' hints' A' = true := by
  by_cases hop : ∀ l, op ≠ .noise l
  · obtain ⟨X', Z', ht, hb⟩ := h.tracks.gate hop hb
    exact ⟨X', Z', cs, hints, A, h.gate hop ht, rfl, hb⟩
  · obtain ⟨l, rfl⟩ : ∃ l, op = .noise l := by simpa using hop
    obtain ⟨c, hints', A', hc, hm, ht, hb⟩ := book_sound hN cs hb
    exact ⟨X, Z, c :: cs, hints', A', h.noise hc hm, ht, hb⟩

private theorem Exact.sweep (h : Exact W den view names ops X Z cs) (hN : W.Named names) {ops' : List Op}
    {hints : List Nat} {A : Nat} {k : Nat → Nat → List Nat → Nat → Bool}
    (hb : W.sweep den ops' X Z hints A k = true) :
    ∃ X' Z' cs' hints' A', Exact W den view names (ops' ++ ops) X' Z' cs' ∧
      A' + owed W names.length cs = A + owed W names.length cs' ∧ k X' Z' hints' A' = true := by
  induction ops' generalizing k with
  | nil => exact ⟨X, Z, cs, hints, A, h, rfl, hb⟩
  | cons op ops' ih =>
    obtain ⟨X₁, Z₁, cs₁, hints₁, A₁, h₁, e₁, hb₁⟩ := ih hb
    obtain ⟨X₂, Z₂, cs₂, hints₂, A₂, h₂, e₂, hb₂⟩ := h₁.back hN hb₁
    exact ⟨X₂, Z₂, cs₂, hints₂, A₂, h₂, by omega, hb₂⟩

private theorem Stretches.exactTail {n : Nat} {accs : List Nat} (h : W.Stretches den ops X Z accs n) (hv : W.Views view)
    (hN : W.Named names) :
    ∃ cs, Exact W den view names ops X Z cs ∧ accs.sum = owed W names.length cs ∧ ops.length ≤ n := by
  induction h with
  | done =>
    have zero : owed W names.length [] ≤ names.length * 0 := tot_le_mul fun i _ => by simp [load]
    exact ⟨[], .nil hv, (Nat.le_zero.1 zero).symm, Nat.le_refl 0⟩
  | more h _ ih =>
    obtain ⟨cs, ht, hs, hn⟩ := ih
    simp only [stretchOk, Bool.and_eq_true, Nat.ble_eq] at h
    obtain ⟨X₁, Z₁, cs', _, A, ht', e, hk⟩ := ht.sweep hN h.2
    simp only [Bool.and_eq_true, Nat.beq_eq] at hk
    obtain ⟨⟨rfl, rfl⟩, rfl⟩ := hk
    refine ⟨cs', ht', ?_, ?_⟩
    · rw [List.sum_cons, hs, e, Nat.zero_add]
    · rw [List.length_append]; exact Nat.add_le_add h.1 hn

end

/-- **The exact law of a circuit.**  The noise acts on the followed detectors exactly like the channels of the noisy
operations, and the accounts hold their loads. -/
theorem Stretches.exact {den : Nat} {ops : List Op} {X Z n : Nat} {accs : List Nat} (h : W.Stretches den ops X Z accs n)
    {view : (Nat → Bool) → Nat} (hv : W.Views view) (start : view PauliFrame.none.m = 0) {names : List Nat}
    (hN : W.Named names) :
    ∃ cs : List Channel, Booked W names den ops cs ∧ cs.length ≤ n ∧
      accs.sum = tot names.length (fun i => load i cs * 2 ^ (W.w * i)) ∧
      ∀ g : Nat → Rat, outcome den (fun s => g (view s.m)) ops .none = flipped den (fun y => g (pick names y)) cs quiet := by
  obtain ⟨cs, h, hs, hn⟩ := h.exactTail hv hN
  refine ⟨cs, h.booked, Nat.le_trans h.length_le hn, hs, fun g => ?_⟩
  have := h.eq g 0 .none quiet (by rw [finish_none, start, pick_quiet]; rfl)
  simpa only [Nat.zero_xor] using this

/-- The same, and the channels are those of the operations themselves (`noisy`), if the marks can be read off from the
results. -/
theorem Stretches.known {den : Nat} {ops : List Op} {X Z n : Nat} {accs : List Nat} (h : W.Stretches den ops X Z accs n)
    {view : (Nat → Bool) → Nat} (hv : W.Views view) {names : List Nat} (hN : W.Named names) (pos : 0 < den)
    {mark : (Nat → Bool) → Option Nat} (reads : Tells view names mark) :
    ∃ cs : List Channel, (∀ c ∈ cs, mass c ≤ den) ∧ cs.length ≤ n ∧
      accs.sum = tot names.length (fun i => load i cs * 2 ^ (W.w * i)) ∧ (∀ i, names.length ≤ i → load i cs = 0) ∧
      ∀ {r : Rat} {den' : Nat} {ops' : List Op}, 0 ≤ r → r ≤ 1 → 0 < den' → Op.Below r den' den ops' ops →
        Exclusive den' (noisy mark ops') ∧
          (∀ i, (load i (noisy mark ops') : Rat) / den' ≤ r * ((load i cs : Rat) / den)) ∧
          (∀ l, .noise l ∈ ops' → (l.map Fault.p).sum ≤ den') ∧
          ∀ {f : PauliFrame → Rat} {g : Nat → Rat}, (∀ s, f s ≤ g (view s.m)) →
            outcome den' f ops' .none ≤ flipped den' (fun y => g (pick names y)) (noisy mark ops') quiet := by
  obtain ⟨cs, h, hs, hn⟩ := h.tail hv hN
  refine ⟨cs, h.mass_le, Nat.le_trans h.length_le hn, hs, h.outside, fun h₀ h₁ pos' below => ?_⟩
  obtain ⟨cs', masses, loads, proper, -, covers, known⟩ := h.le h₀ h₁ pos pos' below
  rw [← known mark reads]
  refine ⟨⟨pos', masses⟩, loads, proper, fun {f g} hf => ?_⟩
  have := covers hf 0 .none quiet (by rw [finish_none, reads.1, pick_quiet]; rfl)
  simpa only [Nat.zero_xor] using this

end LerProof.Sweep
