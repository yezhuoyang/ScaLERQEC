import LerProof.SoundWindow
import LerProof.SoundTrellis
/-!
# The pass for windows whose operations serve several slots

The pass of `SoundWindow` books an operation for one slot, and all its faults on the account of this slot.  Here the faults of
an operation are grouped by what they do:

* the faults of the mask `zeros` do nothing that the circuit under check could see.  The kernel computes for each of them
  that it flips the empty set, from the circuit itself; the certificate cannot claim it;
* each cell is a slot with the mask of the faults that flip exactly what the slot flips, and this is checked as before.

What can be seen depends on the circuit under check.  For all decoders this is the circuit itself, and then a fault that flips
only a detector of the other type can be seen as well.  For the decoders that read the detectors of a mask it is the circuit
in which the other detectors never fire, see `Strip`.  The same functions serve both.

The slots are numbered window by window: `slot / 2 ^ e` is the window.  An operation belongs to one window, all its cells are
slots of this window, and it is counted for one of the `M` classes of the window, whose numerator is at least that of the
faults that can be seen.  The entry of a slot in the table `info` is one number, with what the slot flips in the lowest `A`
bits, then the node where it begins in `B` bits, and then the set of the nodes that are reached from its end.  With this the
kernel sees that two cells of an operation never lie on one path.

`Stages.sound` says what the accepted pass means: there is a list of entries in the sense of `Show.Ok`.
-/
namespace LerProof
open DecoderProof

/-- An operation as the pass reads it: plain, or shown in window `t` for the class `i`, with the mask of the faults that do
nothing, and with the cells: slots with the masks of their faults. -/
inductive Tag where
  | plain (c : Code)
  | shown (c : Code) (t i zeros : Nat) (cells : List (Nat × Nat))

def Tag.op : Tag → Op
  | .plain c => c.op
  | .shown c _ _ _ _ => c.op

/-- How the slots are numbered, and how the entries of the table are read. -/
structure Format where
  e : Nat
  M : Nat
  A : Nat
  B : Nat

namespace Format

/-- What the slot with this entry flips. -/
def flips (F : Format) (I : Nat) : Nat := Nat.mod I (Nat.pow 2 F.A)
/-- Where it begins. -/
def tail (F : Format) (I : Nat) : Nat := Nat.mod (Nat.shiftRight I F.A) (Nat.pow 2 F.B)
/-- The nodes that are reached from its end. -/
def after (F : Format) (I : Nat) : Nat := Nat.shiftRight I (Nat.add F.A F.B)

end Format

namespace Backward
open Trellis (strict strict_eq)

section
variable (P : Backward)

/-- The faults of the mask flip the set `name`.  Goes on with their numerator. -/
noncomputable def taken (b X Z name : Nat) (l : List Fault) : Nat → Nat → (Nat → Bool) → Bool :=
  List.rec (fun mask q k => if! (Nat.beq mask 0) then (k q) else false)
    (fun a _ ih mask q k =>
      if! (Nat.beq mask 0) then (k q) else (if! (Nat.beq (Nat.land mask 1) 1) then
        (if! (Nat.beq (P.effect b X Z a) name) then (ih (Nat.shiftRight mask 1) (Nat.add q a.p) k) else false)
      else (ih (Nat.shiftRight mask 1) q k))) l

/-- What goes on with the accounts. -/
abbrev Rest := Nat → Bool

/-- The cells of an operation of window `t`.  `used` are the faults that are already in a group, `tails` the nodes where the cells so
far begin, and `after` what is reached from their ends. -/
noncomputable def cellsOk (F : Format) (info : Bin) (den lo t b X Z : Nat) (l : List Fault) (k : Rest) (cells : List (Nat × Nat)) :
    Nat → Nat → Nat → Nat → Bool :=
  List.rec (fun _ _ _ acc => k acc)
    (fun c _ ih used tails after acc => strict (info.get c.1) (fun I => strict (F.tail I) (fun u =>
      if! (Nat.beq (Nat.shiftRight c.1 F.e) t) then (if! (Nat.ble lo c.1) then
      (if! (Nat.beq (Nat.land used c.2) 0) then
      (if! (Nat.beq (Nat.land (Nat.shiftRight after u) 1) 0) then
      (if! (Nat.beq (Nat.land (F.after I) tails) 0) then
        (P.taken b X Z (F.flips I) l c.2 0 (fun q => if! (Nat.ble q den) then
          (ih (Nat.lor used c.2) (Nat.lor tails (Nat.shiftLeft 1 u)) (Nat.lor after (F.after I))
            (Nat.add acc (Nat.shiftLeft q (Nat.mul P.w (Nat.sub c.1 lo))))) else false))
      else false) else false) else false) else false) else false))) cells

/-- The lane of a class. -/
def classLane (F : Format) (t i : Nat) : Nat := Nat.add (Nat.shiftLeft t F.e) i

/-- A noisy operation of window `t` and class `i`. -/
noncomputable def shownNoise (F : Format) (info : Bin) (den lo b t i zeros : Nat) (cells : List (Nat × Nat)) (l : List Fault)
    (k : Step) (X Z : Nat) (hints : List Nat) (acc : Nat) : Bool :=
  if! (Nat.blt i F.M) then (if! (Nat.ble F.M (Nat.pow 2 F.e)) then (if! (Nat.ble lo (classLane F t i)) then
  (if! (Nat.ble (massOf l) den) then
    (P.taken b X Z 0 l zeros 0 (fun z => if! (Nat.ble (massOf l) (Nat.add z (info.get (classLane F t i)))) then
      (P.cellsOk F info den lo t b X Z l (fun acc => k X Z hints acc) cells zeros 0 0
        (Nat.add acc (Nat.shiftLeft 1 (Nat.mul P.w (Nat.sub (classLane F t i) lo))))) else false))
  else false) else false) else false) else false

/-- An operation that is shown must be a noisy one. -/
noncomputable def shownOp (F : Format) (info : Bin) (den lo b t i zeros : Nat) (cells : List (Nat × Nat)) (op : Op) : Step → Step :=
  Op.rec (fun _ => reject) (fun _ => reject) (fun _ _ => reject) (fun _ _ => reject) (fun _ => reject) (fun _ _ => reject)
    (P.shownNoise F info den lo b t i zeros cells) op

/-- One operation, backwards. -/
noncomputable def tagStep (F : Format) (info : Bin) (den b lo : Nat) (g : Tag) : Step → Step :=
  Tag.rec (P.free den b) (fun c t i zeros cells => P.shownOp F info den lo b t i zeros cells c.op) g

/-- Some operations, from the last to the first. -/
noncomputable def tagPass (F : Format) (info : Bin) (den b lo : Nat) (tags : List Tag) : Step → Step :=
  List.rec (fun k => k) (fun g _ ih k => ih (P.tagStep F info den b lo g k)) tags

/-- How often an operation books something, at most, and at least once. -/
noncomputable def bookings (tags : List Tag) : Nat :=
  List.rec 0 (fun g _ ih => Nat.succ (Tag.rec (fun _ => ih) (fun _ _ _ _ cells => List.rec ih (fun _ _ n => Nat.succ n) cells) g)) tags

/-- At most `c` bookings by operations that take the sets `X`, `Z` after them, which begin at detector `b`, to the sets `X'`, `Z'`
before them, which begin at detector `b'`.  The accounts `acc` begin with lane `lo`. -/
noncomputable def stageOk (F : Format) (den : Nat) (info : Bin) (tags : List Tag) (c b s b' lo X Z X' Z' : Nat) (hints : List Nat)
    (acc : Nat) : Bool :=
  if! (Nat.beq (Nat.add b' s) b) then
    (if! (Nat.ble (bookings tags) c) then
      (P.tagPass F info den b lo tags (P.arrive s X' Z' acc) X Z hints 0) else false) else false

/-- All operations from some point of the circuit on, stage by stage, as in `Legs`. -/
inductive Stages (F : Format) (den : Nat) (info : Bin) : List Op → (b X Z : Nat) → List Nat → (n : Nat) → Prop
  | done (b : Nat) : Stages F den info [] b 0 0 [] 0
  | more {tags : List Tag} {ops ops' : List Op} {c b s b' lo X Z X' Z' acc n : Nat} {hints accs : List Nat}
      (h : P.stageOk F den info tags c b s b' lo X Z X' Z' hints acc = true) (same : tags.map Tag.op = ops)
      (rest : Stages F den info ops' b X Z accs n) :
      Stages F den info (ops ++ ops') b' X' Z' (Nat.shiftLeft acc (Nat.mul P.w lo) :: accs) (Nat.add c n)

end

/-! ## What the pass means -/

/-- A cell: the slot, the outcomes, and their numerator. -/
structure Cell where
  slot : Nat
  ks : List Nat
  q : Nat

/-- An operation that is shown: its number, the lane of its class, the outcomes that do nothing, and its cells. -/
structure Show where
  j : Nat
  lane : Nat
  zero : List Nat
  cells : List Cell

/-- Two slots do not lie on one path. -/
def Clear (F : Format) (info : Bin) (r r' : Nat) : Prop :=
  (F.after (info.get r)).testBit (F.tail (info.get r')) = false ∧ (F.after (info.get r')).testBit (F.tail (info.get r)) = false

/-- The entry is right for the law `π`, if what is seen in a draw is `S`. -/
structure Show.Ok (F : Format) (info : Bin) (den : Nat) (π : Nat → Nat → Rat) (S : Draw → Nat) (e : Show) : Prop where
  nodup : e.zero.Nodup
  still : ∀ o : Draw, o e.j ∈ e.zero → S o = S (o.set e.j 0)
  quiet : 1 - (info.get e.lane : Rat) / den ≤ rsum e.zero (π e.j)
  sorted : ∀ c ∈ e.cells, c.ks.Nodup
  effect : ∀ c ∈ e.cells, ∀ o : Draw, o e.j ∈ c.ks → S o = S (o.set e.j 0) ^^^ F.flips (info.get c.slot)
  rate : ∀ c ∈ e.cells, rsum c.ks (π e.j) = (c.q : Rat) / den
  home : ∀ c ∈ e.cells, c.slot >>> F.e = e.lane >>> F.e
  small : ∀ c ∈ e.cells, c.q ≤ den
  first : e.lane % 2 ^ F.e < F.M
  other : ∀ c ∈ e.cells, ∀ k ∈ c.ks, k ∉ e.zero
  apart : e.cells.Pairwise fun c c' => (∀ k ∈ c.ks, k ∉ c'.ks) ∧ Clear F info c.slot c'.slot

/-- What an operation books: one for its class, and the numerators of its cells. -/
def Show.debts (e : Show) : List (Nat × Nat) := (e.lane, 1) :: e.cells.map fun c => (c.slot, c.q)

/-- The accounts of some debts. -/
def bill (w : Nat) : List (Nat × Nat) → Nat
  | [] => 0
  | d :: ds => d.2 <<< (w * d.1) + bill w ds

theorem bill_append (w : Nat) (ds ds' : List (Nat × Nat)) : bill w (ds ++ ds') = bill w ds + bill w ds' := by
  induction ds with
  | nil => exact (Nat.zero_add _).symm
  | cons d ds ih => rw [List.cons_append, bill, bill, ih, Nat.add_assoc]

/-- The debts of all entries. -/
abbrev debts (es : List Show) : List (Nat × Nat) := es.flatMap Show.debts

theorem debts_cons (e : Show) (es : List Show) : debts (e :: es) = (e.lane, 1) :: (e.cells.map fun c => (c.slot, c.q)) ++ debts es :=
  List.flatMap_cons

/-- What is known about the operations after some point of the circuit, as in `Listing`. -/
structure Scene (P : Backward) (F : Format) (info : Bin) (den : Nat) (view : (Nat → Bool) → Nat) (ops : List Op) (X Z : Nat → Nat)
    (es : List Show) : Prop where
  tracks : Track.Tracks (fun s => view (Sweep.finish ops s).m) X Z P.results.get
  proper : ∀ c ∈ Draw.nums ops, c.sum ≤ den
  entries : ∀ e ∈ es, e.Ok F info den (Draw.chance den (Draw.nums ops)) (Draw.sight view ops) ∧ e.j < Draw.count ops
  distinct : es.Pairwise fun a b => a.j ≠ b.j

open Track (bitsBefore phasesBefore)
open Sweep (finish finish_none)

variable {P : Backward} {F : Format} {info : Bin}

section
variable {den : Nat} {view : (Nat → Bool) → Nat} {ops : List Op} {X Z : Nat → Nat} {es : List Show}

theorem Scene.nil (hv : Track.Views P.results.get view) : Scene P F info den view [] (fun _ => 0) (fun _ => 0) [] where
  tracks := ⟨fun _ _ => (Nat.xor_zero _).symm, fun _ _ => (Nat.xor_zero _).symm, fun s => hv s.m⟩
  proper := nofun
  entries := nofun
  distinct := .nil

theorem Scene.gate (t : Scene P F info den view ops X Z es) {op : Op} (hop : ∀ l, op ≠ .noise l) :
    Scene P F info den view (op :: ops) (bitsBefore X Z P.results.get op) (phasesBefore X Z op) es := by
  cases op with
  | noise l => exact absurd rfl (hop l)
  | _ => exact ⟨t.tracks.before _, t.proper, t.entries, t.distinct⟩

/-- An entry stays right if a noisy operation comes before the others. -/
private theorem later {e : Show} (l : List Fault) (ok : e.Ok F info den (Draw.chance den (Draw.nums ops)) (Draw.sight view ops))
    (lt : e.j < Draw.count ops) :
    e.Ok F info den (Draw.chance den (Draw.nums (.noise l :: ops))) (Draw.sight view (.noise l :: ops)) := by
  have ne : e.j ≠ (Draw.nums ops).length := by rw [Draw.nums_length]; exact Nat.ne_of_lt lt
  have same (ks : List Nat) : rsum ks (Draw.chance den (Draw.nums (.noise l :: ops)) e.j) = rsum ks (Draw.chance den (Draw.nums ops) e.j) :=
    rsum_congr fun k _ => if_neg ne
  refine { ok with
    quiet := by rw [same]; exact ok.quiet
    rate := fun c hc => (same _).trans (ok.rate c hc)
    still := fun o ho => ?_
    effect := fun c hc o ho => ?_ }
  · show Draw.flipOf view ops l (o (Draw.count ops)) ^^^ Draw.sight view ops o
      = Draw.flipOf view ops l ((o.set e.j 0) (Draw.count ops)) ^^^ Draw.sight view ops (o.set e.j 0)
    rw [Draw.set_other o (Nat.ne_of_gt lt), ok.still o ho]
  · show Draw.flipOf view ops l (o (Draw.count ops)) ^^^ Draw.sight view ops o
      = Draw.flipOf view ops l ((o.set e.j 0) (Draw.count ops)) ^^^ Draw.sight view ops (o.set e.j 0) ^^^ _
    rw [Draw.set_other o (Nat.ne_of_gt lt), ok.effect c hc o ho, Nat.xor_assoc]

theorem Scene.noise (t : Scene P F info den view ops X Z es) {l : List Fault} (room : (l.map Fault.p).sum ≤ den) :
    Scene P F info den view (.noise l :: ops) X Z es where
  tracks := t.tracks
  proper := List.forall_mem_cons.2 ⟨room, t.proper⟩
  entries e he := ⟨later l (t.entries e he).1 (t.entries e he).2, Nat.lt_succ_of_lt (t.entries e he).2⟩
  distinct := t.distinct

/-- An outcome of a new operation changes what is seen by the effect of its fault. -/
private theorem hit (start : view (fun _ => false) = 0) (t : Scene P F info den view ops X Z es) {l : List Fault} {o : Draw} {name : Nat}
    (each : ∃ k a, o (Draw.count ops) = k + 1 ∧ l[k]? = some a ∧ Track.effect X Z P.results.get a = name) :
    Draw.sight view (.noise l :: ops) o = Draw.sight view (.noise l :: ops) (o.set (Draw.count ops) 0) ^^^ name := by
  show Draw.flipOf view ops l (o (Draw.count ops)) ^^^ Draw.sight view ops o
    = Draw.flipOf view ops l ((o.set (Draw.count ops) 0) (Draw.count ops))
      ^^^ Draw.sight view ops (o.set (Draw.count ops) 0) ^^^ name
  obtain ⟨k, a, hk, ha, eff⟩ := each
  have seen := t.tracks.hit .none a
  have none : view (finish ops PauliFrame.none).m = 0 := by rw [finish_none]; exact start
  simp only [none, Nat.zero_xor, eff] at seen
  rw [Draw.set_at, Draw.sight_set_high (Nat.le_refl _), hk]
  simp only [Draw.flipOf, ha, seen, Nat.zero_xor]
  exact Nat.xor_comm _ _

/-- The probabilities of the outcomes of a new operation. -/
private theorem chance_new (l : List Fault) (ks : List Nat) (pos : ∀ k ∈ ks, 0 < k) :
    rsum ks (Draw.chance den (Draw.nums (.noise l :: ops)) (Draw.count ops))
      = (((ks.map fun k => (l.map Fault.p).getD (k - 1) 0).sum : Nat) : Rat) / den := by
  rw [← rsum_ratio]
  refine rsum_congr fun k hk => ?_
  show (if Draw.count ops = (Draw.nums ops).length then Draw.chanceOf den (l.map Fault.p) 0 1 k else _) = _
  have := Draw.chanceOf_succ (den := den) (l.map Fault.p) 0 1 (k - 1)
  rw [show 0 + (k - 1) + 1 = k by have := pos k hk; omega] at this
  rw [if_pos (Draw.nums_length ops).symm, this]

/-- Some outcomes of a new operation, as the pass finds them. -/
structure Found (P : Backward) (X Z : Nat → Nat) (l : List Fault) (mask name : Nat) (ks : List Nat) (q : Nat) : Prop where
  sorted : ks.Pairwise (· < ·)
  each : ∀ k ∈ ks, 0 < k ∧ mask.testBit (k - 1) = true ∧ ∃ a, l[k - 1]? = some a ∧ Track.effect X Z P.results.get a = name
  sum : q = (ks.map fun k => (l.map Fault.p).getD (k - 1) 0).sum

/-- The cells of a new operation. -/
structure Cells (P : Backward) (F : Format) (info : Bin) (X Z : Nat → Nat) (den t : Nat) (l : List Fault) (used : Nat) (cs : List Cell) :
    Prop where
  found : ∀ c ∈ cs, ∃ mask, used &&& mask = 0 ∧ Found P X Z l mask (F.flips (info.get c.slot)) c.ks c.q
  home : ∀ c ∈ cs, c.slot >>> F.e = t
  small : ∀ c ∈ cs, c.q ≤ den
  apart : cs.Pairwise fun c c' => (∀ k ∈ c.ks, k ∉ c'.ks) ∧ Clear F info c.slot c'.slot

private theorem disjoint_masks {a b i : Nat} (h : a &&& b = 0) (ha : a.testBit i = true) (hb : b.testBit i = true) : False := by
  have := congrArg (Nat.testBit · i) h
  simp only [Nat.testBit_and, ha, hb, Nat.zero_testBit] at this
  exact Bool.noConfusion this

/-- An operation that is shown: its entry. -/
theorem Scene.add (start : view (fun _ => false) = 0) (t : Scene P F info den view ops X Z es) {l : List Fault} (pos : 0 < den)
    (room : (l.map Fault.p).sum ≤ den) {τ i zeros z : Nat} {ks : List Nat} {cs : List Cell} (hi : i < F.M) (hM : F.M ≤ 2 ^ F.e)
    (none : Found P X Z l zeros 0 ks z) (vis : (l.map Fault.p).sum ≤ z + info.get (classLane F τ i))
    (cells : Cells P F info X Z den τ l zeros cs) :
    Scene P F info den view (.noise l :: ops) X Z (⟨Draw.count ops, classLane F τ i, 0 :: ks, cs⟩ :: es) where
  tracks := t.tracks
  proper := List.forall_mem_cons.2 ⟨room, t.proper⟩
  distinct := List.pairwise_cons.2 ⟨fun e he => Nat.ne_of_gt (t.entries e he).2, t.distinct⟩
  entries := by
    refine List.forall_mem_cons.2 ⟨⟨?_, Nat.lt_succ_self _⟩, fun e he =>
      ⟨later l (t.entries e he).1 (t.entries e he).2, Nat.lt_succ_of_lt (t.entries e he).2⟩⟩
    have lane : classLane F τ i = 2 ^ F.e * τ + i := by
      show τ <<< F.e + i = _; rw [Nat.shiftLeft_eq, Nat.mul_comm]
    have ie : i < 2 ^ F.e := Nat.lt_of_lt_of_le hi hM
    have den₀ : (0 : Rat) < den := by exact_mod_cast pos
    have reach {name mask : Nat} {ks : List Nat} {q : Nat} (f : Found P X Z l mask name ks q) {o : Draw} (ho : o (Draw.count ops) ∈ ks) :
        ∃ k a, o (Draw.count ops) = k + 1 ∧ l[k]? = some a ∧ Track.effect X Z P.results.get a = name := by
      obtain ⟨p, _, a, ha, eff⟩ := f.each _ ho
      exact ⟨o (Draw.count ops) - 1, a, by omega, ha, eff⟩
    refine
      { nodup := List.nodup_cons.2 ⟨fun h => Nat.lt_irrefl 0 (none.each 0 h).1, none.sorted.imp Nat.ne_of_lt⟩
        still := fun o ho => ?_
        quiet := ?_
        sorted := fun c hc => by obtain ⟨_, _, f⟩ := cells.found c hc; exact f.sorted.imp Nat.ne_of_lt
        effect := fun c hc o ho => by obtain ⟨_, _, f⟩ := cells.found c hc; exact hit start t (reach f ho)
        rate := fun c hc => by
          obtain ⟨_, _, f⟩ := cells.found c hc
          rw [f.sum]; exact chance_new l _ fun k hk => (f.each k hk).1
        home := fun c hc => ?_
        small := cells.small
        first := by
          show classLane F τ i % _ < _
          rw [lane, Nat.mul_add_mod, Nat.mod_eq_of_lt ie]; exact hi
        other := fun c hc k hk hz => ?_
        apart := cells.apart }
    · cases List.mem_cons.1 ho with
      | inl h =>
        have : o.set (Draw.count ops) 0 = o := funext fun x => by
          simp only [Draw.set]; split
          · next e => rw [e]; exact h.symm
          · rfl
        exact congrArg _ this.symm
      | inr h => exact (hit start t (reach none h)).trans (Nat.xor_zero _)
    · rw [rsum_cons, chance_new l ks fun k hk => (none.each k hk).1, ← none.sum]
      have zero : Draw.chance den (Draw.nums (.noise l :: ops)) (Draw.count ops) 0 = 1 - (((l.map Fault.p).sum : Nat) : Rat) / den := by
        show (if Draw.count ops = (Draw.nums ops).length then Draw.chanceOf den (l.map Fault.p) 0 1 0 else _) = _
        rw [if_pos (Draw.nums_length ops).symm, Draw.chanceOf_zero]
      rw [zero]
      have cast : (((l.map Fault.p).sum : Nat) : Rat) ≤ (z : Rat) + (info.get (classLane F τ i) : Rat) := by
        rw [← Rat.natCast_add]; exact Rat.natCast_le_natCast.2 vis
      have := Rat.mul_le_mul_of_nonneg_right cast (Rat.le_of_lt (Rat.inv_pos.2 den₀))
      show 1 - (info.get (classLane F τ i) : Rat) / den ≤ _
      rw [Rat.div_def, Rat.div_def, Rat.div_def]; grind
    · show c.slot >>> F.e = classLane F τ i >>> F.e
      rw [cells.home c hc, lane, Nat.shiftRight_eq_div_pow, Nat.mul_add_div (Nat.two_pow_pos _), Nat.div_eq_of_lt ie, Nat.add_zero]
    · obtain ⟨mask, dis, f⟩ := cells.found c hc
      cases List.mem_cons.1 hz with
      | inl h => subst h; exact Nat.lt_irrefl 0 (f.each 0 hk).1
      | inr h => exact disjoint_masks dis (none.each k h).2.1 (f.each k hk).2.1

end

/-! ## The functions of the pass -/

/-- What `taken` does. -/
private theorem taken_sound {b X Z name : Nat} {l : List Fault} {mask : Nat} {k : Nat → Bool} (h : P.taken b X Z name l mask 0 k = true) :
    ∃ ks q, Found P (P.sets b X) (P.sets b Z) l mask name ks q ∧ k q = true := by
  have gen : ∀ (l : List Fault) (mask q i : Nat), P.taken b X Z name l mask q k = true →
      ∃ ks : List Nat, ks.Pairwise (· < ·) ∧
        (∀ c ∈ ks, i < c ∧ mask.testBit (c - (i + 1)) = true ∧ ∃ a, l[c - (i + 1)]? = some a ∧ P.effect b X Z a = name) ∧
        k (q + (ks.map fun c => (l.map Fault.p).getD (c - (i + 1)) 0).sum) = true := by
    clear h l mask
    intro l
    induction l with
    | nil => intro mask q i h; obtain ⟨_, h⟩ := test_iff.1 h; exact ⟨[], .nil, nofun, h⟩
    | cons a l ih =>
      intro mask q i h
      change (if! (Nat.beq mask 0) then (k q) else (if! (Nat.beq (Nat.land mask 1) 1) then
        (if! (Nat.beq (P.effect b X Z a) name) then
          (P.taken b X Z name l (Nat.shiftRight mask 1) (Nat.add q a.p) k) else false)
        else (P.taken b X Z name l (Nat.shiftRight mask 1) q k) : Bool) : Bool) = true at h
      have shift (ks : List Nat) (hks : ∀ c ∈ ks, i + 1 < c) :
          (ks.map fun c => ((a :: l).map Fault.p).getD (c - (i + 1)) 0) = ks.map fun c => (l.map Fault.p).getD (c - (i + 1 + 1)) 0 :=
        List.map_congr_left fun c hc => by
          have := hks c hc
          rw [show c - (i + 1) = (c - (i + 1 + 1)) + 1 by omega, List.map_cons, List.getD_cons_succ]
      have up {c : Nat} (lt : i + 1 < c) (hm : (mask >>> 1).testBit (c - (i + 1 + 1)) = true)
          (ha : ∃ a', l[c - (i + 1 + 1)]? = some a' ∧ P.effect b X Z a' = name) :
          i < c ∧ mask.testBit (c - (i + 1)) = true ∧ ∃ a', (a :: l)[c - (i + 1)]? = some a' ∧ P.effect b X Z a' = name := by
        rw [Nat.testBit_shiftRight] at hm
        rw [show c - (i + 1) = 1 + (c - (i + 1 + 1)) by omega]
        refine ⟨by omega, hm, ?_⟩
        rw [Nat.add_comm 1]; exact ha
      rw [choose_eq] at h
      split at h
      · exact ⟨[], .nil, nofun, h⟩
      · rw [choose_eq] at h
        split at h
        · next bit =>
          obtain ⟨eff, h⟩ := test_iff.1 h
          obtain ⟨ks, sorted, each, h⟩ := ih _ _ (i + 1) h
          refine ⟨(i + 1) :: ks, List.pairwise_cons.2 ⟨fun c hc => (each c hc).1, sorted⟩, ?_, ?_⟩
          · intro c hc
            cases List.mem_cons.1 hc with
            | inl e =>
              subst e
              refine ⟨Nat.lt_succ_self i, ?_, a, by simp, Nat.eq_of_beq_eq_true eff⟩
              have bit : mask &&& 1 = 1 := Nat.eq_of_beq_eq_true bit
              rw [Nat.sub_self, Nat.testBit_zero]
              rw [Nat.and_one_is_mod] at bit; exact decide_eq_true bit
            | inr hc => obtain ⟨lt, hm, ha⟩ := each c hc; exact up lt hm ha
          · rw [List.map_cons, List.sum_cons, shift ks fun c hc => (each c hc).1, Nat.sub_self, List.map_cons, List.getD_cons_zero,
              ← Nat.add_assoc]
            exact h
        · obtain ⟨ks, sorted, each, h⟩ := ih _ _ (i + 1) h
          refine ⟨ks, sorted, fun c hc => ?_, ?_⟩
          · obtain ⟨lt, hm, ha⟩ := each c hc; exact up lt hm ha
          · rw [shift ks fun c hc => (each c hc).1]; exact h
  obtain ⟨ks, sorted, each, h⟩ := gen l mask 0 0 h
  rw [Nat.zero_add] at h
  exact ⟨ks, _, ⟨sorted, fun c hc => by
    obtain ⟨pos, hm, a, ha, eff⟩ := each c hc
    exact ⟨pos, hm, a, ha, (effect_eq b X Z a).symm.trans eff⟩, rfl⟩, h⟩

private theorem or_zero {a b m : Nat} (h : (a ||| b) &&& m = 0) : a &&& m = 0 ∧ b &&& m = 0 := by
  rw [Nat.and_or_distrib_right] at h; exact Nat.or_eq_zero_iff.1 h

private theorem cellsOk_cons (den lo t b X Z : Nat) (l : List Fault) (k : Rest) (c : Nat × Nat) (cells : List (Nat × Nat))
    (used tails after acc : Nat) : P.cellsOk F info den lo t b X Z l k (c :: cells) used tails after acc =
      strict (info.get c.1) (fun I => strict (F.tail I) (fun u =>
        if! (Nat.beq (Nat.shiftRight c.1 F.e) t) then (if! (Nat.ble lo c.1) then
        (if! (Nat.beq (Nat.land used c.2) 0) then
        (if! (Nat.beq (Nat.land (Nat.shiftRight after u) 1) 0) then
        (if! (Nat.beq (Nat.land (F.after I) tails) 0) then
          (P.taken b X Z (F.flips I) l c.2 0 (fun q => if! (Nat.ble q den) then
            (P.cellsOk F info den lo t b X Z l k cells (Nat.lor used c.2) (Nat.lor tails (Nat.shiftLeft 1 u))
              (Nat.lor after (F.after I)) (Nat.add acc (Nat.shiftLeft q (Nat.mul P.w (Nat.sub c.1 lo))))) else false))
        else false) else false) else false) else false) else false)) := rfl

/-- What `cellsOk` does. -/
private theorem cells_sound {den lo t b X Z : Nat} {l : List Fault} {k : Rest} {cells : List (Nat × Nat)} {used tails after acc : Nat}
    (h : P.cellsOk F info den lo t b X Z l k cells used tails after acc = true) :
    ∃ cs, Cells P F info (P.sets b X) (P.sets b Z) den t l used cs ∧ cs.length = cells.length ∧
      (∀ c ∈ cs, after.testBit (F.tail (info.get c.slot)) = false ∧ F.after (info.get c.slot) &&& tails = 0) ∧
      ∃ acc', k acc' = true ∧ acc' * 2 ^ (P.w * lo) = acc * 2 ^ (P.w * lo) + bill P.w (cs.map fun c => (c.slot, c.q)) := by
  induction cells generalizing used tails after acc with
  | nil => exact ⟨[], ⟨nofun, nofun, nofun, .nil⟩, rfl, nofun, acc, h, rfl⟩
  | cons c cells ih =>
    obtain ⟨r, mask⟩ := c
    rw [cellsOk_cons, strict_eq, strict_eq] at h
    obtain ⟨home, h⟩ := test_iff.1 h
    obtain ⟨above, h⟩ := test_iff.1 h
    obtain ⟨dis, h⟩ := test_iff.1 h
    obtain ⟨no, h⟩ := test_iff.1 h
    obtain ⟨no', h⟩ := test_iff.1 h
    obtain ⟨ks, q, f, h⟩ := taken_sound h
    obtain ⟨small, h⟩ := test_iff.1 h
    obtain ⟨cs, C, len, clear, acc', h, e⟩ := ih h
    have home : r >>> F.e = t := Nat.eq_of_beq_eq_true home
    have above : lo ≤ r := Nat.le_of_ble_eq_true above
    have dis : used &&& mask = 0 := Nat.eq_of_beq_eq_true dis
    have no : (after >>> F.tail (info.get r)) &&& 1 = 0 := Nat.eq_of_beq_eq_true no
    have no' : F.after (info.get r) &&& tails = 0 := Nat.eq_of_beq_eq_true no'
    have bit : after.testBit (F.tail (info.get r)) = false := by
      rw [Nat.and_one_is_mod] at no
      rw [show F.tail (info.get r) = F.tail (info.get r) + 0 from rfl, ← Nat.testBit_shiftRight, Nat.testBit_zero, no]; rfl
    refine ⟨⟨r, ks, q⟩ :: cs, ⟨?_, List.forall_mem_cons.2 ⟨home, C.home⟩,
      List.forall_mem_cons.2 ⟨Nat.le_of_ble_eq_true small, C.small⟩, List.pairwise_cons.2 ⟨fun c hc => ?_, C.apart⟩⟩,
      congrArg Nat.succ len, List.forall_mem_cons.2 ⟨⟨bit, no'⟩, fun c hc => ?_⟩, acc', h, ?_⟩
    · refine List.forall_mem_cons.2 ⟨⟨mask, dis, f⟩, fun c hc => ?_⟩
      obtain ⟨mask', dis', f'⟩ := C.found c hc
      exact ⟨mask', (or_zero dis').1, f'⟩
    · obtain ⟨mask', dis', f'⟩ := C.found c hc
      refine ⟨fun k hk hk' => disjoint_masks (or_zero dis').2 (f.each k hk).2.1 (f'.each k hk').2.1, ?_, ?_⟩
      · have := (clear c hc).1
        rw [show Nat.lor after (F.after (info.get r)) = after ||| F.after (info.get r) from rfl, Nat.testBit_or,
          Bool.or_eq_false_iff] at this
        exact this.2
      · have := (clear c hc).2
        rw [show Nat.lor tails (Nat.shiftLeft 1 (F.tail (info.get r))) = tails ||| 1 <<< F.tail (info.get r) from rfl,
          Nat.and_or_distrib_left, Nat.or_eq_zero_iff] at this
        have := congrArg (Nat.testBit · (F.tail (info.get r))) this.2
        simpa [Nat.testBit_and, Nat.testBit_shiftLeft] using this
    · have := clear c hc
      constructor
      · have := this.1
        rw [show Nat.lor after (F.after (info.get r)) = after ||| F.after (info.get r) from rfl, Nat.testBit_or,
          Bool.or_eq_false_iff] at this
        exact this.1
      · have := this.2
        rw [show Nat.lor tails (Nat.shiftLeft 1 (F.tail (info.get r))) = tails ||| 1 <<< F.tail (info.get r) from rfl,
          Nat.and_or_distrib_left, Nat.or_eq_zero_iff] at this
        exact this.1
    · rw [e, List.map_cons, bill, ← Nat.add_assoc]; congr 1
      show (acc + q <<< (P.w * (r - lo))) * _ = _
      rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.add_mul, Nat.mul_assoc q, ← Nat.pow_add, ← Nat.mul_add, Nat.sub_add_cancel above]

section
variable {den b lo A : Nat} {view : (Nat → Bool) → Nat} {ops : List Op} {es : List Show} {hints : List Nat} {k : Step}

/-- The pass went on with `k`, and what it passed on is right for the operations `ops`: the sets, the entries, and the
accounts, which have grown by what the new entries owe; and the new entries have at most `n` debts. -/
private def Shown (P : Backward) (F : Format) (info : Bin) (den : Nat) (view : (Nat → Bool) → Nat) (lo b : Nat) (ops : List Op)
    (es : List Show) (n A : Nat) (k : Step) : Prop :=
  ∃ X Z es' hints A', Scene P F info den view ops (P.sets b X) (P.sets b Z) es' ∧
    A' * 2 ^ (P.w * lo) + bill P.w (debts es) = A * 2 ^ (P.w * lo) + bill P.w (debts es') ∧
    (debts es').length ≤ (debts es).length + n ∧ k X Z hints A' = true

variable (hP : P.Masks) (pos : 0 < den) (start : view (fun _ => false) = 0) {X Z : Nat}
  (tail : Scene P F info den view ops (P.sets b X) (P.sets b Z) es)

include tail in
private theorem fits_sound' {n p : Nat} {l : List Fault} (sum : (l.map Fault.p).sum = n * p)
    (h : fits den n p k X Z hints A = true) : Shown P F info den view lo b (.noise l :: ops) es 1 A k := by
  obtain ⟨room, h⟩ := test_iff.1 h
  exact ⟨X, Z, es, hints, A, tail.noise (sum ▸ Nat.le_of_ble_eq_true room), rfl, Nat.le_succ _, h⟩

include hP tail in
/-- A plain operation. -/
private theorem free_sound' {c : Code} (h : P.free den b c k X Z hints A = true) :
    Shown P F info den view lo b (c.op :: ops) es 1 A k := by
  cases c with
  | gate op =>
    by_cases hop : ∀ l, op ≠ .noise l
    · obtain ⟨X', Z', hints', hX, hZ, h⟩ := gate_sound hP hop h
      exact ⟨X', Z', es, hints', A, hX ▸ hZ ▸ tail.gate hop, rfl, Nat.le_succ _, h⟩
    · obtain ⟨l, rfl⟩ : ∃ l, op = .noise l := by simpa using hop
      obtain ⟨room, h⟩ := test_iff.1 h
      exact ⟨X, Z, es, hints, A, tail.noise (massOf_eq l ▸ Nat.le_of_ble_eq_true room), rfl, Nat.le_succ _, h⟩
  | flipX p q => exact fits_sound' tail (by simp [List.sum_cons]) h
  | flipZ p q => exact fits_sound' tail (by simp [List.sum_cons]) h
  | one p q => exact fits_sound' tail (by simp only [List.map, List.sum_cons, List.sum_nil]; omega) h
  | two p q r => exact fits_sound' tail (by simp only [List.map, List.sum_cons, List.sum_nil]; omega) h

include start pos tail in
/-- An operation that is shown. -/
private theorem shown_sound {t i zeros : Nat} {cells : List (Nat × Nat)} {op : Op}
    (h : P.shownOp F info den lo b t i zeros cells op k X Z hints A = true) :
    Shown P F info den view lo b (op :: ops) es (cells.length + 1) A k := by
  cases op with
  | noise l =>
    obtain ⟨hi, h⟩ := test_iff.1 h
    obtain ⟨hM, h⟩ := test_iff.1 h
    obtain ⟨above, h⟩ := test_iff.1 h
    obtain ⟨room, h⟩ := test_iff.1 h
    obtain ⟨ks, z, none, h⟩ := taken_sound h
    obtain ⟨vis, h⟩ := test_iff.1 h
    obtain ⟨cs, C, len, _, A', h, e⟩ := cells_sound h
    have hi : i < F.M := Eq.mp Nat.blt_eq hi
    have hM : F.M ≤ 2 ^ F.e := Nat.le_of_ble_eq_true hM
    have above : lo ≤ classLane F t i := Nat.le_of_ble_eq_true above
    rw [massOf_eq, Nat.ble_eq] at room vis
    refine ⟨X, Z, _ :: es, hints, A', tail.add start pos room hi hM none vis C, ?_, ?_, h⟩
    · rw [debts_cons, List.cons_append, bill, bill_append, e]
      show (A + 1 <<< (P.w * (classLane F t i - lo))) * _ + _ + _
        = _ + (1 <<< (P.w * classLane F t i) + (bill P.w (cs.map fun c => (c.slot, c.q)) + _))
      rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.add_mul, Nat.mul_assoc 1, ← Nat.pow_add, ← Nat.mul_add, Nat.sub_add_cancel above]
      omega
    · rw [debts_cons, List.length_append, List.length_cons, List.length_map, len]; omega
  | _ => exact Bool.noConfusion (show false = true from h)

/-- The bookings of one operation. -/
private def Tag.many : Tag → Nat
  | .plain _ => 1
  | .shown _ _ _ _ cells => cells.length + 1

private theorem bookings_cons (g : Tag) (tags : List Tag) : bookings (g :: tags) = bookings tags + Tag.many g := by
  cases g with
  | plain => rfl
  | shown c t i zeros cells =>
    show Nat.succ (List.rec (bookings tags) (fun _ _ n => Nat.succ n) cells) = bookings tags + (cells.length + 1)
    have (cells : List (Nat × Nat)) : (List.rec (bookings tags) (fun _ _ n => Nat.succ n) cells : Nat) = bookings tags + cells.length := by
      induction cells with
      | nil => rfl
      | cons _ cells ih => rw [List.length_cons, ← Nat.add_assoc, ← ih]
    rw [this]; rfl

include hP start pos tail

/-- Some operations, backwards. -/
private theorem tags_sound {tags : List Tag} (h : P.tagPass F info den b lo tags k X Z hints A = true) :
    Shown P F info den view lo b (tags.map Tag.op ++ ops) es (bookings tags) A k := by
  induction tags generalizing k with
  | nil => exact ⟨X, Z, es, hints, A, tail, rfl, Nat.le_refl _, h⟩
  | cons g tags ih =>
    obtain ⟨X₁, Z₁, es₁, hints₁, A₁, tail₁, e₁, n₁, h⟩ := ih h
    have one : Shown P F info den view lo b (g.op :: (tags.map Tag.op ++ ops)) es₁ (Tag.many g) A₁ k := by
      cases g with
      | plain c => exact free_sound' hP tail₁ h
      | shown c t i zeros cells => exact shown_sound pos start tail₁ h
    obtain ⟨X₂, Z₂, es₂, hints₂, A₂, tail₂, e₂, n₂, h⟩ := one
    exact ⟨X₂, Z₂, es₂, hints₂, A₂, tail₂, by omega, by rw [bookings_cons]; omega, h⟩

end

/-- **All stages, backwards.**  The operations that are shown have entries, and the accounts are what these owe. -/
theorem Stages.sound (hP : P.Masks) {view : (Nat → Bool) → Nat} (hv : Track.Views P.results.get view)
    (start : view (fun _ => false) = 0) {den b X Z n : Nat} (pos : 0 < den) {ops : List Op} {accs : List Nat}
    (h : P.Stages F den info ops b X Z accs n) :
    ∃ es, Scene P F info den view ops (P.sets b X) (P.sets b Z) es ∧ accs.sum = bill P.w (debts es) ∧ (debts es).length ≤ n := by
  induction h with
  | done b => exact ⟨[], sets_zero hP b ▸ .nil hv, rfl, Nat.le_refl 0⟩
  | @more tags ops ops' c b s b' lo X Z X' Z' acc n hints accs h same _ ih =>
    obtain ⟨es, tail, sum, len⟩ := ih
    obtain ⟨hb, h⟩ := test_iff.1 h
    obtain ⟨hc, h⟩ := test_iff.1 h
    obtain ⟨X₁, Z₁, es', _, A, tail, e, more, h⟩ := tags_sound hP pos start tail h
    simp only [arrive, test_iff, Nat.beq_eq] at h
    obtain ⟨rfl, hX, hZ⟩ := h
    have hb : b' + s = b := Nat.eq_of_beq_eq_true hb
    refine ⟨es', same ▸ ?_, ?_, ?_⟩
    · rw [move_sound hP hX hb, move_sound hP hZ hb]; exact tail
    · rw [List.sum_cons, sum, show Nat.shiftLeft A (Nat.mul P.w lo) = A * 2 ^ (P.w * lo) from Nat.shiftLeft_eq _ _, e,
        Nat.zero_mul, Nat.zero_add]
    · exact Nat.le_trans more (by rw [Nat.add_comm]; exact Nat.add_le_add (Nat.le_of_ble_eq_true hc) len)

end Backward
end LerProof
