import LerProof.WindowCircuit
import LerProof.WindowLines
import LerProof.SoundView
/-!
# A checked floor for a circuit: the pass

The kernel goes backwards through the circuit, as in `Backward`, and keeps for each qubit what a bit flip and a phase flip
would flip from there on.  Here all detectors and the observable are followed, and the noise is treated in another way:
nothing is presumed about what a fault does.  A noisy operation is either *plain*, and then only the sum of its
probabilities is checked, or it is *listed* for a slot.  Then a mask tells which of its faults do exactly what the slot
does, the kernel checks this for each of them, and it books two numbers on the account of the slot: the numerator of the
listed faults, and that of all faults of the operation.

`Legs.sound` says what the accepted pass means: there is a list of entries in the sense of `Entry.Ok`, one for each
listed operation, and the accounts are their sums.
-/
namespace LerProof
open DecoderProof

/-- An operation as the pass reads it: plain, or listed for a slot with the faults of the mask. -/
inductive Mark where
  | plain (c : Code)
  | listed (c : Code) (slot mask : Nat)

def Mark.op : Mark → Op
  | .plain c => c.op
  | .listed c _ _ => c.op

namespace Backward

section
variable (P : Backward)

/-- The sum of the numerators of some faults. -/
noncomputable def massOf (l : List Fault) : Nat := List.rec 0 (fun a _ ih => Nat.add a.p ih) l

/-- `n` faults with the numerator `p` each have at most the total probability one. -/
noncomputable def fits (den n p : Nat) (k : Step) (X Z : Nat) (hints : List Nat) (acc : Nat) : Bool :=
  if! (Nat.ble (Nat.mul n p) den) then (k X Z hints acc) else false

/-- A noisy operation that is not listed. -/
noncomputable def freeNoise (den : Nat) (l : List Fault) (k : Step) (X Z : Nat) (hints : List Nat) (acc : Nat) : Bool :=
  if! (Nat.ble (massOf l) den) then (k X Z hints acc) else false

noncomputable def freeGate (den b : Nat) (op : Op) : Step → Step :=
  Op.rec P.onH P.onS P.onCX P.onCZ P.onR (P.onM b) (freeNoise den) op

/-- A plain operation. -/
noncomputable def free (den b : Nat) (c : Code) : Step → Step :=
  Code.rec (P.freeGate den b) (fun p _ => fits den 1 p) (fun p _ => fits den 1 p) (fun p _ => fits den 3 p)
    (fun p _ _ => fits den 15 p) c

/-- The faults of the mask flip the set `name`.  Goes on with the numerator of these faults and with that of all faults. -/
noncomputable def marked (b X Z name : Nat) (l : List Fault) : Nat → Nat → Nat → (Nat → Nat → Bool) → Bool :=
  List.rec (fun mask q m k => if! (Nat.beq mask 0) then (k q m) else false)
    (fun a _ ih mask q m k =>
      if! (Nat.beq (Nat.land mask 1) 1) then
        (if! (Nat.beq (P.effect b X Z a) name) then (ih (Nat.shiftRight mask 1) (Nat.add q a.p) (Nat.add m a.p) k) else false)
      else (ih (Nat.shiftRight mask 1) q (Nat.add m a.p) k)) l

/-- Book the numerators `q` and `m` on the account of the slot.  The accounts begin at slot `lo`, and each has two lanes. -/
noncomputable def book (den lo slot : Nat) (k : Step) (X Z : Nat) (hints : List Nat) (acc q m : Nat) : Bool :=
  if! (Nat.ble m den) then (if! (Nat.ble q m) then (if! (Nat.ble lo slot) then
    (k X Z hints (Nat.add acc (Nat.shiftLeft (Nat.add q (Nat.shiftLeft m P.w)) (Nat.mul (Nat.mul 2 P.w) (Nat.sub slot lo)))))
    else false) else false) else false

noncomputable def reject (_ : Step) (_ _ : Nat) (_ : List Nat) (_ : Nat) : Bool := false

/-- A listed operation: it must be a noisy one. -/
noncomputable def listedOp (den b lo : Nat) (names : Bin) (slot mask : Nat) (op : Op) : Step → Step :=
  Op.rec (fun _ => reject) (fun _ => reject) (fun _ _ => reject) (fun _ _ => reject) (fun _ => reject) (fun _ _ => reject)
    (fun l k X Z hints acc => P.marked b X Z (names.get slot) l mask 0 0 (P.book den lo slot k X Z hints acc)) op

/-- One operation, backwards. -/
noncomputable def step (den b lo : Nat) (names : Bin) (m : Mark) : Step → Step :=
  Mark.rec (P.free den b) (fun c slot mask => P.listedOp den b lo names slot mask c.op) m

/-- Some operations, from the last to the first. -/
noncomputable def pass (den b lo : Nat) (names : Bin) (marks : List Mark) : Step → Step :=
  List.rec (fun k => k) (fun m _ ih k => ih (P.step den b lo names m k)) marks

/-- At most `c` operations that take the sets `X`, `Z` after them, which begin at detector `b`, to the sets `X'`, `Z'` before them,
which begin at detector `b'`.  The slot `names.get r` flips, and `acc` has the accounts of the slots from number `lo` on. -/
noncomputable def legOk (den : Nat) (names : Bin) (marks : List Mark) (c b s b' lo X Z X' Z' : Nat) (hints : List Nat)
    (acc : Nat) : Bool :=
  if! (Nat.beq (Nat.add b' s) b) then
    (if! (Nat.ble (List.rec 0 (fun _ _ ih => Nat.succ ih) marks) c) then
      (P.pass den b lo names marks (P.arrive s X' Z' acc) X Z hints 0) else false) else false

/-- All operations from some point of the circuit on, leg by leg.  The sets there are `X` and `Z` and begin at detector `b`.
There are at most `n` operations, and `accs` lists their accounts. -/
inductive Legs (den : Nat) (names : Bin) : List Op → (b X Z : Nat) → List Nat → (n : Nat) → Prop
  | done (b : Nat) : Legs den names [] b 0 0 [] 0
  | more {marks : List Mark} {ops ops' : List Op} {c b s b' lo X Z X' Z' acc n : Nat} {hints accs : List Nat}
      (h : P.legOk den names marks c b s b' lo X Z X' Z' hints acc = true) (same : marks.map Mark.op = ops)
      (rest : Legs den names ops' b X Z accs n) :
      Legs den names (ops ++ ops') b' X' Z' (Nat.shiftLeft acc (Nat.mul (Nat.mul 2 P.w) lo) :: accs) (Nat.add c n)

end

/-! ## What the pass means -/

open Track (Tracks bitsBefore phasesBefore combine)
open Sweep (finish finish_none)

/-- The accounts of some entries: for each slot, a lane for the listed faults and a lane for all faults. -/
def owed (w : Nat) : List Entry → Nat
  | [] => 0
  | e :: es => (e.q + e.m <<< w) <<< (2 * w * e.slot) + owed w es

/-- What is known about the operations after some point of the circuit: `X` and `Z` are what the flips of the qubits flip
there, and the entries are right. -/
structure Listing (P : Backward) (den : Nat) (view : (Nat → Bool) → Nat) (names : Bin) (ops : List Op) (X Z : Nat → Nat)
    (es : List Entry) : Prop where
  tracks : Tracks (fun s => view (finish ops s).m) X Z P.results.get
  proper : ∀ c ∈ Draw.nums ops, c.sum ≤ den
  entries : ∀ e ∈ es, e.Ok den (Draw.chance den (Draw.nums ops)) (Draw.sight view ops) names.get ∧ e.j < Draw.count ops ∧
    e.q ≤ e.m
  distinct : Entry.Distinct es
  short : es.length ≤ ops.length

variable {P : Backward}

theorem massOf_eq (l : List Fault) : massOf l = (l.map Fault.p).sum := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.map_cons, List.sum_cons, ← ih]; rfl

theorem rsum_ratio (ks : List Nat) (g : Nat → Nat) (den : Nat) :
    rsum ks (fun k => ((g k : Nat) : Rat) / den) = (((ks.map g).sum : Nat) : Rat) / den := by
  induction ks with
  | nil => rw [List.map_nil, List.sum_nil, rsum_nil, show ((0 : Nat) : Rat) = 0 from rfl, Rat.div_def]; grind
  | cons k ks ih => rw [rsum_cons, ih, List.map_cons, List.sum_cons, Rat.natCast_add]; grind

section
variable {den : Nat} {view : (Nat → Bool) → Nat} {names : Bin} {ops : List Op} {X Z : Nat → Nat} {es : List Entry}

/-- At the end of the circuit there is nothing. -/
theorem Listing.nil (hv : Track.Views P.results.get view) : Listing P den view names [] (fun _ => 0) (fun _ => 0) [] where
  tracks := ⟨fun _ _ => (Nat.xor_zero _).symm, fun _ _ => (Nat.xor_zero _).symm, fun s => hv s.m⟩
  proper := nofun
  entries := nofun
  distinct := .nil
  short := Nat.le_refl 0

/-- A gate changes only the sets. -/
theorem Listing.gate (t : Listing P den view names ops X Z es) {op : Op} (hop : ∀ l, op ≠ .noise l) :
    Listing P den view names (op :: ops) (bitsBefore X Z P.results.get op) (phasesBefore X Z op) es := by
  cases op with
  | noise l => exact absurd rfl (hop l)
  | _ => exact ⟨t.tracks.before _, t.proper, t.entries, t.distinct, Nat.le_succ_of_le t.short⟩

/-- An entry stays right if a noisy operation comes before the others. -/
private theorem later {e : Entry} {name : Nat → Nat} (l : List Fault)
    (ok : e.Ok den (Draw.chance den (Draw.nums ops)) (Draw.sight view ops) name) (lt : e.j < Draw.count ops) :
    e.Ok den (Draw.chance den (Draw.nums (.noise l :: ops))) (Draw.sight view (.noise l :: ops)) name := by
  have ne : e.j ≠ (Draw.nums ops).length := by rw [Draw.nums_length]; exact Nat.ne_of_lt lt
  have same (k : Nat) : Draw.chance den (Draw.nums (.noise l :: ops)) e.j k = Draw.chance den (Draw.nums ops) e.j k :=
    if_neg ne
  refine ⟨(same 0).trans ok.none, (rsum_congr fun k _ => same k).trans ok.some, ok.nodup, ok.pos, fun o ho => ?_, ok.le⟩
  show Draw.flipOf view ops l (o (Draw.count ops)) ^^^ Draw.sight view ops o
    = Draw.flipOf view ops l ((o.set e.j 0) (Draw.count ops)) ^^^ Draw.sight view ops (o.set e.j 0) ^^^ name e.slot
  rw [Draw.set_other o (Nat.ne_of_gt lt), ok.effect o ho, Nat.xor_assoc]

/-- A noisy operation that is not listed. -/
theorem Listing.noise (t : Listing P den view names ops X Z es) {l : List Fault} (room : (l.map Fault.p).sum ≤ den) :
    Listing P den view names (.noise l :: ops) X Z es where
  tracks := t.tracks
  proper := List.forall_mem_cons.2 ⟨room, t.proper⟩
  entries e he := ⟨later l (t.entries e he).1 (t.entries e he).2.1, Nat.lt_succ_of_lt (t.entries e he).2.1, (t.entries e he).2.2⟩
  distinct := t.distinct
  short := Nat.le_succ_of_le t.short

/-- A listed operation: its entry. -/
theorem Listing.add (start : view (fun _ => false) = 0) (t : Listing P den view names ops X Z es) {l : List Fault}
    {slot q : Nat} {ks : List Nat} (room : (l.map Fault.p).sum ≤ den) (sorted : ks.Pairwise (· < ·))
    (each : ∀ k ∈ ks, 0 < k ∧ ∃ a, l[k - 1]? = some a ∧ Track.effect X Z P.results.get a = names.get slot)
    (sum : q = (ks.map fun k => (l.map Fault.p).getD (k - 1) 0).sum) (q_le : q ≤ (l.map Fault.p).sum) :
    Listing P den view names (.noise l :: ops) X Z (⟨Draw.count ops, slot, q, (l.map Fault.p).sum, ks⟩ :: es) where
  tracks := t.tracks
  proper := List.forall_mem_cons.2 ⟨room, t.proper⟩
  distinct := List.pairwise_cons.2 ⟨fun e he => Nat.ne_of_gt (t.entries e he).2.1, t.distinct⟩
  short := Nat.succ_le_succ t.short
  entries := by
    refine List.forall_mem_cons.2 ⟨⟨⟨?none, ?some, sorted.imp Nat.ne_of_lt, fun h => Nat.lt_irrefl 0 (each 0 h).1, ?effect, room⟩,
      Nat.lt_succ_self _, q_le⟩, fun e he =>
      ⟨later l (t.entries e he).1 (t.entries e he).2.1, Nat.lt_succ_of_lt (t.entries e he).2.1, (t.entries e he).2.2⟩⟩
    case none =>
      show (if Draw.count ops = (Draw.nums ops).length then Draw.chanceOf den (l.map Fault.p) 0 1 0 else _) = _
      rw [if_pos (Draw.nums_length ops).symm, Draw.chanceOf_zero]
    case some =>
      have one (k : Nat) (hk : k ∈ ks) : Draw.chance den (Draw.nums (.noise l :: ops)) (Draw.count ops) k
          = (((l.map Fault.p).getD (k - 1) 0 : Nat) : Rat) / den := by
        show (if Draw.count ops = (Draw.nums ops).length then Draw.chanceOf den (l.map Fault.p) 0 1 k else _) = _
        have := Draw.chanceOf_succ (den := den) (l.map Fault.p) 0 1 (k - 1)
        rw [show 0 + (k - 1) + 1 = k by have := (each k hk).1; omega] at this
        rw [if_pos (Draw.nums_length ops).symm, this]
      show rsum ks _ = (q : Rat) / den
      rw [rsum_congr one, rsum_ratio, sum]
    case effect =>
      intro o ho
      show Draw.flipOf view ops l (o (Draw.count ops)) ^^^ Draw.sight view ops o
        = Draw.flipOf view ops l ((o.set (Draw.count ops) 0) (Draw.count ops))
          ^^^ Draw.sight view ops (o.set (Draw.count ops) 0) ^^^ names.get slot
      obtain ⟨pos, a, ha, eff⟩ := each _ ho
      have pos : 0 < o (Draw.count ops) := pos
      have ha : l[o (Draw.count ops) - 1]? = some a := ha
      obtain ⟨k, hk⟩ : ∃ k, o (Draw.count ops) = k + 1 := ⟨o (Draw.count ops) - 1, by omega⟩
      rw [hk, Nat.add_sub_cancel] at ha
      have seen := t.tracks.hit .none a
      have none : view (finish ops PauliFrame.none).m = 0 := by rw [finish_none]; exact start
      simp only [none, Nat.zero_xor, eff] at seen
      rw [Draw.set_at, Draw.sight_set_high (Nat.le_refl _), hk]
      simp only [Draw.flipOf, ha, seen, Nat.zero_xor]
      exact Nat.xor_comm _ _

end

/-! ## The functions of the pass -/

/-- The sets of the listed qubits together. -/
private theorem wide_gather (b x v u : Nat) (l : List Nat) :
    wide b (P.gather x l v) ^^^ u = combine (P.sets b x) (wide b v ^^^ u) l := by
  induction l with
  | nil => rfl
  | cons q l ih =>
    show wide b (P.part x q ^^^ P.gather x l v) ^^^ u = P.sets b x q ^^^ combine (P.sets b x) (wide b v ^^^ u) l
    rw [wide_xor, Nat.xor_assoc, ih]; rfl

/-- The pass computes what a fault flips. -/
theorem effect_eq (b X Z : Nat) (a : Fault) :
    P.effect b X Z a = Track.effect (P.sets b X) (P.sets b Z) P.results.get a := by
  have results (l : List Nat) :
      (List.rec 0 (fun i _ ih => Nat.xor (P.results.get i) ih) l : Nat) = combine P.results.get 0 l := by
    induction l with
    | nil => rfl
    | cons i l ih => rw [combine, ← ih]; rfl
  show wide b (P.gather X a.x (P.gather Z a.z 0)) ^^^ _ = _
  rw [wide_gather, wide_gather, wide_zero, Nat.zero_xor, results]; rfl

/-- One gate, backwards: the pass goes on with the sets before the gate. -/
theorem gate_sound (hP : P.Masks) {op : Op} (hop : ∀ l, op ≠ .noise l) {den b X Z A : Nat} {hints : List Nat}
    {k : Step} (h : P.freeGate den b op k X Z hints A = true) :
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

/-- What `marked` does: the faults of the mask are the outcomes `ks`, counted from `i + 1`. -/
private theorem marked_sound {b X Z name : Nat} {l : List Fault} {mask q m : Nat} {k : Nat → Nat → Bool} (i : Nat)
    (h : P.marked b X Z name l mask q m k = true) :
    ∃ ks : List Nat, ks.Pairwise (· < ·) ∧
      (∀ c ∈ ks, i < c ∧ ∃ a, l[c - (i + 1)]? = some a ∧ P.effect b X Z a = name) ∧
      k (q + (ks.map fun c => (l.map Fault.p).getD (c - (i + 1)) 0).sum) (m + massOf l) = true := by
  induction l generalizing mask q m i with
  | nil =>
    obtain ⟨_, h⟩ := test_iff.1 h
    exact ⟨[], .nil, nofun, h⟩
  | cons a l ih =>
    change (if! (Nat.beq (Nat.land mask 1) 1) then (if! (Nat.beq (P.effect b X Z a) name) then
        (P.marked b X Z name l (Nat.shiftRight mask 1) (Nat.add q a.p) (Nat.add m a.p) k) else false)
      else (P.marked b X Z name l (Nat.shiftRight mask 1) q (Nat.add m a.p) k) : Bool) = true at h
    have mass : massOf (a :: l) = a.p + massOf l := rfl
    have shift (ks : List Nat) (hks : ∀ c ∈ ks, i + 1 < c) :
        (ks.map fun c => ((a :: l).map Fault.p).getD (c - (i + 1)) 0) = ks.map fun c => (l.map Fault.p).getD (c - (i + 1 + 1)) 0 :=
      List.map_congr_left fun c hc => by
        have := hks c hc
        rw [show c - (i + 1) = (c - (i + 1 + 1)) + 1 by omega, List.map_cons, List.getD_cons_succ]
    rw [choose_eq] at h
    split at h
    · obtain ⟨eff, h⟩ := test_iff.1 h
      obtain ⟨ks, sorted, each, h⟩ := ih (i + 1) h
      refine ⟨(i + 1) :: ks, List.pairwise_cons.2 ⟨fun c hc => (each c hc).1, sorted⟩, ?_, ?_⟩
      · intro c hc
        cases List.mem_cons.1 hc with
        | inl e => subst e; exact ⟨Nat.lt_succ_self i, a, by simp, Nat.eq_of_beq_eq_true eff⟩
        | inr hc =>
          obtain ⟨lt, a', ha', e'⟩ := each c hc
          refine ⟨Nat.lt_of_succ_lt lt, a', ?_, e'⟩
          rw [show c - (i + 1) = (c - (i + 1 + 1)) + 1 by omega]; exact ha'
      · rw [List.map_cons, List.sum_cons, shift ks fun c hc => (each c hc).1, mass, Nat.sub_self, List.map_cons,
          List.getD_cons_zero]
        have : q + (a.p + (ks.map fun c => (l.map Fault.p).getD (c - (i + 1 + 1)) 0).sum)
            = Nat.add q a.p + (ks.map fun c => (l.map Fault.p).getD (c - (i + 1 + 1)) 0).sum := (Nat.add_assoc ..).symm
        rw [this, ← Nat.add_assoc]; exact h
    · obtain ⟨ks, sorted, each, h⟩ := ih (i + 1) h
      refine ⟨ks, sorted, fun c hc => ?_, ?_⟩
      · obtain ⟨lt, a', ha', e'⟩ := each c hc
        refine ⟨Nat.lt_of_succ_lt lt, a', ?_, e'⟩
        rw [show c - (i + 1) = (c - (i + 1 + 1)) + 1 by omega]; exact ha'
      · rw [shift ks fun c hc => (each c hc).1, mass, ← Nat.add_assoc]; exact h

section
variable {den b lo A : Nat} {view : (Nat → Bool) → Nat} {names : Bin} {ops : List Op} {es : List Entry} {hints : List Nat}
  {k : Step}

/-- The pass went on with `k`, and what it passed on is right for the operations `ops`: the sets, the entries, and the
accounts, which have grown by what the new entries owe. -/
private def Reached (P : Backward) (den : Nat) (view : (Nat → Bool) → Nat) (names : Bin) (lo b : Nat) (ops : List Op)
    (es : List Entry) (A : Nat) (k : Step) : Prop :=
  ∃ X Z es' hints A', Listing P den view names ops (P.sets b X) (P.sets b Z) es' ∧
    A' * 2 ^ (2 * P.w * lo) + owed P.w es = A * 2 ^ (2 * P.w * lo) + owed P.w es' ∧ k X Z hints A' = true

variable (hP : P.Masks) (start : view (fun _ => false) = 0) {X Z : Nat}
  (tail : Listing P den view names ops (P.sets b X) (P.sets b Z) es)

include tail in
/-- Noise that is not listed. -/
private theorem fits_sound {n p : Nat} {l : List Fault} (sum : (l.map Fault.p).sum = n * p)
    (h : fits den n p k X Z hints A = true) : P.Reached den view names lo b (.noise l :: ops) es A k := by
  obtain ⟨room, h⟩ := test_iff.1 h
  exact ⟨X, Z, es, hints, A, tail.noise (sum ▸ Nat.le_of_ble_eq_true room), rfl, h⟩

include hP tail in
/-- A plain operation. -/
private theorem free_sound {c : Code} (h : P.free den b c k X Z hints A = true) :
    P.Reached den view names lo b (c.op :: ops) es A k := by
  cases c with
  | gate op =>
    by_cases hop : ∀ l, op ≠ .noise l
    · obtain ⟨X', Z', hints', hX, hZ, h⟩ := gate_sound hP hop h
      exact ⟨X', Z', es, hints', A, hX ▸ hZ ▸ tail.gate hop, rfl, h⟩
    · obtain ⟨l, rfl⟩ : ∃ l, op = .noise l := by simpa using hop
      obtain ⟨room, h⟩ := test_iff.1 h
      exact ⟨X, Z, es, hints, A, tail.noise (massOf_eq l ▸ Nat.le_of_ble_eq_true room), rfl, h⟩
  | flipX p q => exact fits_sound tail (by simp [List.sum_cons]) h
  | flipZ p q => exact fits_sound tail (by simp [List.sum_cons]) h
  | one p q => exact fits_sound tail (by simp only [List.map, List.sum_cons, List.sum_nil]; omega) h
  | two p q r => exact fits_sound tail (by simp only [List.map, List.sum_cons, List.sum_nil]; omega) h

include start tail in
/-- A listed operation. -/
private theorem listed_sound {slot mask : Nat} {op : Op} (h : P.listedOp den b lo names slot mask op k X Z hints A = true) :
    P.Reached den view names lo b (op :: ops) es A k := by
  cases op with
  | noise l =>
    obtain ⟨ks, sorted, each, h⟩ := marked_sound 0
      (show P.marked b X Z (names.get slot) l mask 0 0 (P.book den lo slot k X Z hints A) = true from h)
    obtain ⟨room, h⟩ := test_iff.1 h
    obtain ⟨q_le, h⟩ := test_iff.1 h
    obtain ⟨above, h⟩ := test_iff.1 h
    rw [Nat.ble_eq] at room q_le above
    simp only [Nat.zero_add, massOf_eq] at room q_le h each
    refine ⟨X, Z, _ :: es, hints, _, tail.add start (slot := slot) room sorted (fun c hc => ?_) rfl q_le, ?_, h⟩
    · obtain ⟨pos, a, ha, eff⟩ := each c hc
      exact ⟨pos, a, ha, (effect_eq b X Z a).symm.trans eff⟩
    · show (A + (_ + (l.map Fault.p).sum <<< P.w) <<< (2 * P.w * (slot - lo))) * 2 ^ (2 * P.w * lo) + owed P.w es
        = A * 2 ^ (2 * P.w * lo) + ((_ + (l.map Fault.p).sum <<< P.w) <<< (2 * P.w * slot) + owed P.w es)
      generalize (_ + (l.map Fault.p).sum <<< P.w) = T
      have key : T * 2 ^ (2 * P.w * (slot - lo)) * 2 ^ (2 * P.w * lo) = T * 2 ^ (2 * P.w * slot) := by
        rw [Nat.mul_assoc T, ← Nat.pow_add, ← Nat.mul_add, Nat.sub_add_cancel above]
      rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.add_mul, key, Nat.add_assoc]
  | _ => exact Bool.noConfusion (show false = true from h)

include hP start tail

/-- One operation, backwards. -/
private theorem step_sound {m : Mark} (h : P.step den b lo names m k X Z hints A = true) :
    P.Reached den view names lo b (m.op :: ops) es A k := by
  cases m with
  | plain c => exact free_sound hP tail h
  | listed c slot mask => exact listed_sound start tail h

/-- Some operations, backwards. -/
private theorem pass_sound {marks : List Mark} (h : P.pass den b lo names marks k X Z hints A = true) :
    P.Reached den view names lo b (marks.map Mark.op ++ ops) es A k := by
  induction marks generalizing k with
  | nil => exact ⟨X, Z, es, hints, A, tail, rfl, h⟩
  | cons m marks ih =>
    obtain ⟨X₁, Z₁, es₁, hints₁, A₁, tail₁, e₁, h⟩ := ih h
    obtain ⟨X₂, Z₂, es₂, hints₂, A₂, tail₂, e₂, h⟩ := step_sound hP start tail₁ h
    exact ⟨X₂, Z₂, es₂, hints₂, A₂, tail₂, by omega, h⟩

end

/-- One leg, backwards.  The accounts `acc` begin at slot `lo`. -/
private theorem leg_sound (hP : P.Masks) {view : (Nat → Bool) → Nat} (start : view (fun _ => false) = 0) {names : Bin}
    {den c b s b' lo X Z X' Z' acc : Nat} {marks : List Mark} {hints : List Nat}
    (h : P.legOk den names marks c b s b' lo X Z X' Z' hints acc = true) {ops : List Op} {es : List Entry}
    (tail : Listing P den view names ops (P.sets b X) (P.sets b Z) es) :
    marks.length ≤ c ∧ ∃ es', Listing P den view names (marks.map Mark.op ++ ops) (P.sets b' X') (P.sets b' Z') es' ∧
      acc * 2 ^ (2 * P.w * lo) + owed P.w es = owed P.w es' := by
  have count (l : List Mark) : (List.rec 0 (fun _ _ ih => Nat.succ ih) l : Nat) = l.length := by
    induction l with
    | nil => rfl
    | cons _ _ ih => rw [List.length_cons, ← ih]
  simp only [legOk, test_iff, Nat.beq_eq, Nat.ble_eq, count] at h
  obtain ⟨hb, hc, h⟩ := h
  obtain ⟨X₁, Z₁, es', _, A, tail, e, h⟩ := pass_sound hP start tail h
  simp only [arrive, test_iff, Nat.beq_eq] at h
  obtain ⟨rfl, hX, hZ⟩ := h
  rw [move_sound hP hX hb, move_sound hP hZ hb]
  exact ⟨hc, es', tail, by rw [e, Nat.zero_mul, Nat.zero_add]⟩

/-- **All legs, backwards.**  The listed operations have entries, and the accounts are what these owe. -/
theorem Legs.sound (hP : P.Masks) {view : (Nat → Bool) → Nat} (hv : Track.Views P.results.get view)
    (start : view (fun _ => false) = 0) {names : Bin} {den b X Z n : Nat} {ops : List Op} {accs : List Nat}
    (h : P.Legs den names ops b X Z accs n) :
    ∃ es, Listing P den view names ops (P.sets b X) (P.sets b Z) es ∧ accs.sum = owed P.w es ∧ ops.length ≤ n := by
  induction h with
  | done b => exact ⟨[], sets_zero hP b ▸ .nil hv, rfl, Nat.le_refl 0⟩
  | more h same _ ih =>
    obtain ⟨es, tail, sum, len⟩ := ih
    obtain ⟨hc, es', tail, e⟩ := leg_sound hP start h tail
    refine ⟨es', same ▸ tail, ?_, ?_⟩
    · rw [List.sum_cons, sum, ← e]; exact congrArg (· + _) (Nat.shiftLeft_eq _ _)
    · rw [← same, List.length_append, List.length_map]; exact Nat.add_le_add hc len

end Backward
end LerProof
