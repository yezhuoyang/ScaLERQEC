import LogicalQ.NoiseResults
/-!
# The table of a circuit, fast

`tableOf` is slow in the kernel of Lean, and too deep for it if a circuit is large.  `isTable` finds the same in another way (`isTable_right`):

- All sets of outputs that errors on the qubits flip are one number, with `w` bits for every qubit.  The kernel is fast with large numbers.
- The walk goes line by line, and the numbers of a line are computed before it goes on (`known`).  So nothing gets deep.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerCore.Clifford

/-! ## Many sets in one number -/

/-- The bits of `q`. -/
def got (w a q : ℕ) : ℕ := (a >>> (q * w)) % 2 ^ w
def putAt (w a q v : ℕ) : ℕ := a ^^^ ((got w a q ^^^ v) <<< (q * w))

/-- `Sens` in three numbers. -/
structure Flat where
  x : ℕ := 0
  z : ℕ := 0
  recs : ℕ := 0

namespace Flat

def of (w : ℕ) (s : Flat) (P : Product) : ℕ :=
  P.foldr (fun a v => xorIf a.x (got w s.x a.qubit) (xorIf a.z (got w s.z a.qubit) v)) 0
def of₁ (w : ℕ) (s : Flat) (q m : ℕ) : ℕ := xorIf (m.testBit 0) (got w s.x q) (xorIf (m.testBit 1) (got w s.z q) 0)
def of₂ (w : ℕ) (s : Flat) (a b m : ℕ) : ℕ := xorIf (m.testBit 0) (got w s.x a) (xorIf (m.testBit 1) (got w s.z a)
  (xorIf (m.testBit 2) (got w s.x b) (xorIf (m.testBit 3) (got w s.z b) 0)))
def anti (w : ℕ) (s : Flat) (P : Product) (v : ℕ) : Flat := P.foldr (fun a s =>
  { s with
    x := if a.z then putAt w s.x a.qubit (v ^^^ got w s.x a.qubit) else s.x
    z := if a.x then putAt w s.z a.qubit (v ^^^ got w s.z a.qubit) else s.z }) s
def look (w : ℕ) (s : Flat) (n : ℕ) (ks : List ℕ) (v : ℕ) : Flat :=
  { s with recs := ks.foldr (fun k t => putAt w t (n - k) (v ^^^ got w t (n - k))) s.recs }

/-- `back`, on numbers. -/
def back (w D : ℕ) : Op → Pos → Flat → Flat
  | .gate1 g q, _, s =>
    { s with x := putAt w s.x q (s.of₁ w q (g.image.getD 0 0)), z := putAt w s.z q (s.of₁ w q (g.image.getD 1 0)) }
  | .gate2 g a b, _, s =>
    { s with
      x := putAt w (putAt w s.x a (s.of₂ w a b (g.image.getD 0 0))) b (s.of₂ w a b (g.image.getD 2 0))
      z := putAt w (putAt w s.z a (s.of₂ w a b (g.image.getD 1 0))) b (s.of₂ w a b (g.image.getD 3 0)) }
  | .spp _ P, _, s => s.anti w P (s.of w P)
  | .measure _ P, p, s => s.anti w P (got w s.recs p.recs)
  | .reset a, _, s => { s with x := putAt w s.x a.qubit 0, z := putAt w s.z a.qubit 0 }
  | .pad _, _, s => s
  | .feedback k P, p, s => s.look w p.recs [k] (s.of w P)
  | .detector ks, p, s => s.look w p.recs ks (1 <<< p.dets)
  | .observable j ks P, p, s => (s.look w p.recs ks (1 <<< (D + j))).anti w P (1 <<< (D + j))
  | .error _, _, s | .flip, _, s => s

/-- This is always true.  To find it out, the kernel computes the numbers, and it does not forget them. -/
def known (s : Flat) : Bool := Nat.beq s.x s.x && (Nat.beq s.z s.z && Nat.beq s.recs s.recs)

end Flat

/-- The output of this operation has a place in `w` bits. -/
def fitsIn (w D : ℕ) : Op → Pos → Bool
  | .detector _, p => Nat.blt p.dets w
  | .observable j _ _, _ => Nat.blt (D + j) w
  | _, _ => true

/-! ## The walk -/

/-- `goBack`, on numbers.  Also: no output is random without noise because of these operations. -/
def goFlat (w D : ℕ) : List Op → Pos → Flat → Bool × List ℕ × Flat
  | [], _, s => (true, [], s)
  | op :: c, p, s => match goFlat w D c (op.next p) s with
    | (ok, l, t) => (ok && (Nat.beq (t.of w op.gauge) 0 && fitsIn w D op p),
        (match op with | .measure .. => got w t.recs p.recs :: l | _ => l), t.back w D op p)

/-- `Seen`, in numbers. -/
structure Found where
  before : Flat := {}
  inside : Flat := {}
  results : List ℕ := []

/-- The lines with their positions, the last one first, and the position at the end. -/
def places : List Step → Pos → List (Step × Pos) → List (Step × Pos) × Pos
  | [], p, l => (l, p)
  | s :: c, p, l => bif Nat.beq p.recs p.recs && Nat.beq p.dets p.dets then places c (after s.second (after s.first p)) ((s, p) :: l) else ([], p)

def walk (w D : ℕ) : List (Step × Pos) → List Found → Option (List Found)
  | [], l => some l
  | (s, p) :: r, l =>
    let b := goFlat w D s.second (after s.first p) (l.headD {}).before
    let a := goFlat w D s.first p b.2.2
    bif b.1 && (a.1 && a.2.2.known) then walk w D r (⟨a.2.2, b.2.2, a.2.1⟩ :: l) else none

def Found.at (l : List Found) (gap : Gap) : Flat := let s := l.getD gap.line {}; if gap.inside then s.inside else s.before
def Found.result (l : List Found) (i k : ℕ) : ℕ := (l.getD i {}).results.getD k 0

def flipsFlat (w : ℕ) (s : Flat) (word : List Letter) (qs : List ℕ) : ℕ := (word.zip qs).foldr (fun x v => match x.1 with
  | .I => v
  | .X => got w s.x x.2 ^^^ v
  | .Z => got w s.z x.2 ^^^ v
  | .Y => got w s.x x.2 ^^^ (got w s.z x.2 ^^^ v)) 0

def Source.found (w : ℕ) (l : List Found) (m r : ℕ) : Source → Fault
  | .fault gap qs most outcomes => ⟨outcomes.map fun x => (flipsFlat w (Found.at l gap) x.1 qs <<< m, x.2), most⟩
  | .wrong i k p => ⟨[(Found.result l i k <<< m, p)], (1, 1)⟩
  | .pair gap qs i k p => ⟨(letters qs.length).map (fun e => (flipsFlat w (Found.at l gap) e qs <<< m, .div p (.num (2 * 4 ^ qs.length) 0))) ++
      (letters qs.length).map (fun e => ((Found.result l i k ^^^ flipsFlat w (Found.at l gap) e qs) <<< m, .div p (.num (2 * 4 ^ qs.length) 0))), (1, 1)⟩
  | .erased gap qs p outcomes => ⟨(letters qs.length).map (fun e => (1 <<< r ^^^ flipsFlat w (Found.at l gap) e qs <<< m, .div p (.num (4 ^ qs.length) 0))) ++
      outcomes.map (fun x => (flipsFlat w (Found.at l gap) x.1 qs <<< m, x.2)), (1, 1)⟩

/-- Compare row by row.  The kernel computes the number `r` of the next report in every row, so it does not get deep. -/
def rowsAre (w n : ℕ) (l : List Found) (m : ℕ) : List Source → ℕ → List Fault → Bool
  | [], _, [] => true
  | s :: S, r, f :: T => bif Nat.beq r r && (s.below n && decide (s.found w l m r = f)) then rowsAre w n l m S (s.next r) T else false
  | _, _, _ => false

/-- `T` is the table of the circuit, which has at most `w` detectors and observables, and `m` reports. -/
def isTable (n w m : ℕ) (given : List (List Op)) (circuit : List Noisy) (T : List Fault) : Bool := match steps given (clean circuit) with
  | none => false
  | some c => match places c {} [] with
    | (r, last) => bif wellFormed (allOps c) {} && decide (∀ op ∈ allOps c, op.physical n) then
        match walk w last.dets r [{}] with
        | none => false
        | some l => Nat.beq (l.headD {}).before.z 0 && (Nat.beq (reports circuit).length m && rowsAre w n l m (sources circuit) 0 T)
      else false

/-! ## It finds the same -/

section
variable {w D : ℕ}

theorem got_lt (a q : ℕ) : got w a q < 2 ^ w := Nat.mod_lt _ (Nat.two_pow_pos w)

theorem testBit_got (a q i : ℕ) : (got w a q).testBit i = (decide (i < w) && a.testBit (q * w + i)) := by
  rw [got, Nat.testBit_mod_two_pow, Nat.testBit_shiftRight]

theorem got_putAt (a q : ℕ) {v : ℕ} (hv : v < 2 ^ w) (r : ℕ) : got w (putAt w a q v) r = if r = q then v else got w a r := by
  refine Nat.eq_of_testBit_eq fun i => ?_
  have hv' : ∀ j, w ≤ j → v.testBit j = false := fun j hj => Nat.testBit_lt_two_pow (hv.trans_le (Nat.pow_le_pow_right (by simp) hj))
  rw [testBit_got, putAt, Nat.testBit_xor, Nat.testBit_shiftLeft, Nat.testBit_xor, testBit_got]
  by_cases hi : i < w
  · rcases lt_trichotomy r q with h | rfl | h
    · have : ¬ q * w ≤ r * w + i := by
        have := Nat.mul_le_mul_right w (Nat.succ_le_of_lt h)
        rw [Nat.succ_mul] at this; omega
      simp [h.ne, this, testBit_got, hi]
    · simp [hi]
    · have h1 : w ≤ r * w + i - q * w := by
        have := Nat.mul_le_mul_right w (Nat.succ_le_of_lt h)
        rw [Nat.succ_mul] at this; omega
      simp [h.ne', testBit_got, hi, hv' _ h1, Nat.not_lt.2 h1]
  · have := hv' i (Nat.not_lt.1 hi)
    split_ifs <;> simp [hi, this, testBit_got]

/-- The number `a` has the sets of `t`. -/
def Shows (w a : ℕ) (t : Sets) : Prop := ∀ q, got w a q = t.get q

theorem Shows.set {a : ℕ} {t : Sets} (h : Shows w a t) (q : ℕ) {v : ℕ} (hv : v < 2 ^ w) : Shows w (putAt w a q v) (t.set q v) := fun r => by
  rw [got_putAt a q hv, Sets.get_set, h r]

theorem xorIf_lt (b : Bool) {u v : ℕ} (hu : u < 2 ^ w) (hv : v < 2 ^ w) : xorIf b u v < 2 ^ w := by
  unfold xorIf; split_ifs; exacts [Nat.xor_lt_two_pow hu hv, hv]

structure Flat.Shows (w : ℕ) (f : Flat) (s : Sens) : Prop where
  x : Noise.Shows w f.x s.x
  z : Noise.Shows w f.z s.z
  recs : Noise.Shows w f.recs s.recs

theorem Flat.Shows.empty : Flat.Shows w {} {} := by constructor <;> intro q <;> simp [got]

variable {f : Flat} {s : Sens}

theorem Flat.Shows.of (h : f.Shows w s) (P : Product) : f.of w P = s.of P := by simp only [Flat.of, Sens.of, h.x _, h.z _]
theorem Flat.Shows.of₁ (h : f.Shows w s) (q m : ℕ) : f.of₁ w q m = s.of₁ q m := by simp only [Flat.of₁, Sens.of₁, h.x _, h.z _]
theorem Flat.Shows.of₂ (h : f.Shows w s) (a b m : ℕ) : f.of₂ w a b m = s.of₂ a b m := by simp only [Flat.of₂, Sens.of₂, h.x _, h.z _]

theorem of_lt (f : Flat) (P : Product) : f.of w P < 2 ^ w := by
  induction P with
  | nil => exact Nat.two_pow_pos w
  | cons a P ih => exact xorIf_lt _ (got_lt ..) (xorIf_lt _ (got_lt ..) ih)
theorem of₁_lt (f : Flat) (q m : ℕ) : f.of₁ w q m < 2 ^ w := xorIf_lt _ (got_lt ..) (xorIf_lt _ (got_lt ..) (Nat.two_pow_pos w))
theorem of₂_lt (f : Flat) (a b m : ℕ) : f.of₂ w a b m < 2 ^ w :=
  xorIf_lt _ (got_lt ..) (xorIf_lt _ (got_lt ..) (xorIf_lt _ (got_lt ..) (xorIf_lt _ (got_lt ..) (Nat.two_pow_pos w))))

theorem Flat.Shows.anti (h : f.Shows w s) (P : Product) {v : ℕ} (hv : v < 2 ^ w) : (f.anti w P v).Shows w (s.anti P v) := by
  induction P with
  | nil => exact h
  | cons a P ih =>
    have more {n : ℕ} {t : Sets} (b : Bool) (h : Noise.Shows w n t) :
        Noise.Shows w (if b then putAt w n a.qubit (v ^^^ got w n a.qubit) else n) (if b then t.set a.qubit (v ^^^ t.get a.qubit) else t) := by
      split_ifs
      · rw [← h a.qubit]; exact h.set _ (Nat.xor_lt_two_pow hv (got_lt ..))
      · exact h
    exact ⟨more a.z ih.x, more a.x ih.z, ih.recs⟩

theorem Flat.Shows.look (h : f.Shows w s) (n : ℕ) (ks : List ℕ) {v : ℕ} (hv : v < 2 ^ w) : (f.look w n ks v).Shows w (s.look n ks v) := by
  refine ⟨h.x, h.z, ?_⟩
  induction ks with
  | nil => exact h.recs
  | cons k ks ih =>
    simp only [Flat.look, Sens.look, List.foldr_cons] at ih ⊢
    rw [← ih (n - k)]; exact ih.set _ (Nat.xor_lt_two_pow hv (got_lt ..))

theorem Flat.Shows.back (h : f.Shows w s) {op : Op} {p : Pos} (ok : fitsIn w D op p = true) : (f.back w D op p).Shows w (ScalerCore.Clifford.back D op p s) := by
  have one {i : ℕ} (hi : Nat.blt i w = true) : 1 <<< i < 2 ^ w := by
    rw [Nat.one_shiftLeft]; exact Nat.pow_lt_pow_right (by simp) (by simpa [Nat.blt_eq] using hi)
  cases op with
  | gate1 g q =>
    simp only [Flat.back, ScalerCore.Clifford.back, ← h.of₁]
    exact ⟨h.x.set _ (of₁_lt ..), h.z.set _ (of₁_lt ..), h.recs⟩
  | gate2 g a b =>
    have two {n : ℕ} {t : Sets} (hn : Noise.Shows w n t) (i j : ℕ) : Noise.Shows w (putAt w (putAt w n a (f.of₂ w a b i)) b (f.of₂ w a b j))
        ((t.set a (s.of₂ a b i)).set b (s.of₂ a b j)) := by
      rw [← h.of₂, ← h.of₂]; exact (hn.set _ (of₂_lt ..)).set _ (of₂_lt ..)
    exact ⟨two h.x _ _, two h.z _ _, h.recs⟩
  | spp d P => simp only [Flat.back, ScalerCore.Clifford.back, ← h.of P]; exact h.anti P (of_lt ..)
  | measure d P => simp only [Flat.back, ScalerCore.Clifford.back, ← h.recs p.recs]; exact h.anti P (got_lt ..)
  | reset a => exact ⟨h.x.set _ (Nat.two_pow_pos w), h.z.set _ (Nat.two_pow_pos w), h.recs⟩
  | feedback k P => simp only [Flat.back, ScalerCore.Clifford.back, ← h.of P]; exact h.look _ _ (of_lt ..)
  | detector ks => exact h.look _ _ (one ok)
  | observable j ks P => exact (h.look _ _ (one ok)).anti P (one ok)
  | _ => exact h

/-- Without noise, no output is random because of these operations, if the state behind them is `s`. -/
def Calm (D : ℕ) : List Op → Pos → Sens → Prop
  | [], _, _ => True
  | op :: c, p, s => (goBack D c (op.next p) s).2.of op.gauge = 0 ∧ Calm D c (op.next p) s

theorem goFlat_right (h : f.Shows w s) {c : List Op} {p : Pos} (ok : (goFlat w D c p f).1 = true) :
    (goFlat w D c p f).2.1 = (goBack D c p s).1 ∧ (goFlat w D c p f).2.2.Shows w (goBack D c p s).2 ∧ Calm D c p s := by
  induction c generalizing p with
  | nil => exact ⟨rfl, h, trivial⟩
  | cons op c ih =>
    simp only [goFlat, Bool.and_eq_true, Nat.beq_eq] at ok
    obtain ⟨h1, h2, h3⟩ := ih ok.1
    refine ⟨?_, h2.back ok.2.2, by rw [← h2.of]; exact ok.2.1, h3⟩
    cases op <;> simp only [goFlat, goBack, h1, h2.recs _]

theorem goBack_sens (c c' : List Op) (p : Pos) : (goBack D c p (sens D c' (after c p))).2 = sens D (c ++ c') p := by
  induction c generalizing p with
  | nil => rfl
  | cons op c ih => exact congrArg (back D op p) (ih (op.next p))

theorem Calm.gauges {c c' : List Op} {p : Pos} (h : Calm D c p (sens D c' (after c p))) (h' : gaugesOf D c' (after c p) = []) :
    gaugesOf D (c ++ c') p = [] := by
  induction c generalizing p with
  | nil => exact h'
  | cons op c ih =>
    have h1 : (sens D (c ++ c') (op.next p)).of op.gauge = 0 := by rw [← goBack_sens]; exact h.1
    simp only [List.cons_append, gaugesOf, h1, if_true]
    exact ih h.2 h'

theorem look_sens (c : List Step) (p : Pos) : ((look D c p).headD {}).before = sens D (allOps c) p := by
  induction c generalizing p with
  | nil => rfl
  | cons s c ih =>
    show (goBack D s.first p (goBack D s.second (after s.first p) ((look D c _).headD {}).before).2).2 = _
    rw [ih, goBack_sens, goBack_sens, allOps_cons]

structure Found.Shows (w : ℕ) (f : Found) (s : Seen) : Prop where
  before : f.before.Shows w s.before
  inside : f.inside.Shows w s.inside
  results : f.results = s.results

theorem Found.Shows.empty : Found.Shows w {} {} := ⟨.empty, .empty, rfl⟩

theorem head_shows {m : List Found} {l : List Seen} (h : List.Forall₂ (Found.Shows w) m l) : (m.headD {}).before.Shows w (l.headD {}).before := by
  cases h with
  | nil => exact .empty
  | cons a _ => exact a.before

theorem places_eq (c : List Step) (p : Pos) (l : List (Step × Pos)) : (places c p l).2 = after (allOps c) p := by
  induction c generalizing p l with
  | nil => rfl
  | cons s c ih =>
    have : (Nat.beq p.recs p.recs && Nat.beq p.dets p.dets) = true := by simp
    rw [places, this, cond_true, ih, allOps_cons, after_append, after_append]

theorem walk_right {c : List Step} {p : Pos} {r : List (Step × Pos)} {l : List Found}
    (h : walk w D (places c p r).1 [{}] = some l) : ∃ m, List.Forall₂ (Found.Shows w) m (look D c p) ∧ gaugesOf D (allOps c) p = [] ∧ walk w D r m = some l := by
  induction c generalizing p r with
  | nil => exact ⟨[{}], .cons .empty .nil, rfl, h⟩
  | cons s c ih =>
    have : (Nat.beq p.recs p.recs && Nat.beq p.dets p.dets) = true := by simp
    rw [places, this, cond_true] at h
    obtain ⟨m, hm, hg, h⟩ := ih h
    rw [walk] at h
    simp only [Bool.cond_eq_ite] at h
    split_ifs at h with ok
    simp only [Bool.and_eq_true] at ok
    obtain ⟨-, b2, b3⟩ := goFlat_right (head_shows hm) ok.1
    obtain ⟨a1, a2, a3⟩ := goFlat_right b2 ok.2.1
    refine ⟨_, .cons ⟨a2, b2, a1⟩ hm, ?_, h⟩
    rw [look_sens] at b3 a3
    rw [goBack_sens] at a3
    rw [allOps_cons]
    exact a3.gauges (b3.gauges hg)

theorem getD_shows {m : List Found} {l : List Seen} (h : List.Forall₂ (Found.Shows w) m l) (i : ℕ) : (m.getD i {}).Shows w (l.getD i {}) := by
  induction h generalizing i with
  | nil => exact .empty
  | cons a _ ih => cases i with
    | zero => exact a
    | succ i => exact ih i

theorem flipsFlat_eq (h : f.Shows w s) (word : List Letter) (qs : List ℕ) : flipsFlat w f word qs = flipsOf s word qs := by
  simp only [flipsFlat, flipsOf, h.x _, h.z _]; rfl

theorem found_eq {m : List Found} {l : List Seen} (h : List.Forall₂ (Found.Shows w) m l) (s : Source) (k r : ℕ) : s.found w m k r = s.seen l k r := by
  have at' (gap : Gap) : (Found.at m gap).Shows w (Seen.at l gap) := by
    simp only [Found.at, Seen.at]; split_ifs; exacts [(getD_shows h _).inside, (getD_shows h _).before]
  have result (i k : ℕ) : Found.result m i k = Seen.result l i k := by rw [Found.result, Seen.result, (getD_shows h i).results]
  cases s <;> simp only [Source.found, Source.seen, flipsFlat_eq (at' _), result]

theorem rowsAre_right {n k r : ℕ} {l : List Found} {L : List Seen} (hl : List.Forall₂ (Found.Shows w) l L) {S : List Source} {T : List Fault}
    (h : rowsAre w n l k S r T = true) : S.all (·.below n) = true ∧ rowsOf L k S r = T := by
  induction S generalizing T r with
  | nil => cases T with
    | nil => exact ⟨rfl, rfl⟩
    | cons _ _ => cases h
  | cons s S ih => cases T with
    | nil => cases h
    | cons f T =>
      rw [rowsAre, Bool.cond_eq_ite] at h
      split_ifs at h with ok
      simp only [Bool.and_eq_true, decide_eq_true_eq] at ok
      obtain ⟨h1, h2⟩ := ih h
      exact ⟨by simp [ok.2.1, h1], by rw [rowsOf, ← found_eq hl, ok.2.2, h2]⟩

/-- If no output is random without noise, a certificate without claims is accepted. -/
theorem check_ops {c : List Op} (h : wellFormed c {} = true) (g : gaugesOf (after c).dets c {} = [])
    (z : ∀ q, (sens (after c).dets c {}).z.get q = 0) : check (c.map .op) = none := by
  have h0 (l : List Op) (v : Walk) (e : v.error = none) (e' : v.coins = []) : ((l.map ScalerCore.Clifford.Line.op).foldr (visit (after c).dets) v).error = none ∧
      ((l.map ScalerCore.Clifford.Line.op).foldr (visit (after c).dets) v).coins = [] := by
    induction l with
    | nil => exact ⟨e, e'⟩
    | cons a l ih => exact ih
  have h1 := walk_eq (after c).dets (c.map .op) {}
  rw [circuitOf_ops] at h1
  obtain ⟨-, h2, h3⟩ := h1
  have h4 : (sens (after c).dets c {}).z.data.toList.filter (· ≠ 0) = [] := List.filter_eq_nil_iff.2 fun v hv => by
    by_contra hv'
    obtain ⟨q, rfl⟩ := (Sets.mem_data _ (by simpa using hv')).1 hv
    simp [z q] at hv'
  obtain ⟨h5, h6⟩ := h0 c { pos := after c } rfl rfl
  simp only [check, circuitOf_ops, h, if_true, h5, h6, h2, h3, g, h4]
  exact if_pos (by simp [ScalerCore.Clifford.normalize])

end

/-- **`isTable` finds the same as `tableOf`.** -/
theorem isTable_right {n w k : ℕ} {given : List (List Op)} {circuit : List Noisy} {T : List Fault} (h : isTable n w k given circuit T = true) :
    tableOf n given circuit = some T := by
  unfold isTable at h
  split at h
  · cases h
  rename_i c hc
  have last := places_eq c {} []
  generalize hr : places c {} [] = r at h last
  obtain ⟨r, last'⟩ := r
  obtain rfl : last' = after (allOps c) := last
  simp only [Bool.cond_eq_ite] at h
  split_ifs at h with ok
  split at h
  · cases h
  rename_i l hl
  simp only [Bool.and_eq_true, decide_eq_true_eq, Nat.beq_eq] at ok h
  rw [show r = (places c {} []).1 by rw [hr]] at hl
  obtain ⟨m, hm, hg, e⟩ := walk_right hl
  obtain rfl : m = l := Option.some.inj e
  obtain ⟨h1, h2⟩ := rowsAre_right hm h.2.2
  have hz : ∀ q, (sens (after (allOps c)).dets (allOps c) {}).z.get q = 0 := fun q => by
    rw [← look_sens, ← (head_shows hm).z q, h.1]; simp [got]
  rw [tableOf, hc]
  simp only [Option.bind_some]
  rw [if_pos ⟨check_ops ok.1 hg hz, ok.2, h1⟩, h.2.1, h2]

end LogicalQ.Noise
