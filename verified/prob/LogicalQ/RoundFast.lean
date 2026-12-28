import LogicalQ.RoundTable
import LogicalQ.NoiseFast
/-!
# The invariant of a loop, on numbers

`Turn` is what the kernel gets for a loop: what errors before a round flip, what errors after it flip, and the table of one round.  `Turn.ok` goes back through this
one round and compares.  Then `Turn.right` gives the table of `n` rounds, for every `n` for which the end of the loop fits (`Turn.ends`).
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerCore.Clifford

/-! ## Moving many times -/

theorem up_up (k l D v : ℕ) : up k D (up l D v) = up (k + l) D v := by
  have low : up l D v % 2 ^ D = (v % 2 ^ D) <<< l % 2 ^ D := by
    rw [up, Nat.xor_mod_two_pow, Nat.mod_mod, Nat.shiftLeft_eq (v >>> D), Nat.mul_mod_left, Nat.xor_zero]
  have high : up l D v >>> D = v >>> D := by
    rw [up, Nat.shiftRight_xor_distrib, Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt (Nat.mod_lt _ (by positivity)), Nat.zero_xor, Nat.shiftLeft_eq,
      Nat.shiftRight_eq_div_pow _ D, Nat.mul_div_cancel _ (by positivity)]
  have two : ((v % 2 ^ D) <<< l % 2 ^ D) <<< k % 2 ^ D = (v % 2 ^ D) <<< (k + l) % 2 ^ D := by
    rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.mod_mul_mod, Nat.mul_assoc, ← pow_add, Nat.add_comm l k]
  rw [up, low, high, two, up]

theorem up_zero (D v : ℕ) : up 0 D v = v := by
  refine Nat.eq_of_testBit_eq fun i => ?_
  simp only [up, Nat.shiftLeft_zero, Nat.testBit_xor, Nat.testBit_mod_two_pow, Nat.testBit_shiftLeft, Nat.testBit_shiftRight]
  by_cases h : i < D
  · simp [h, show ¬ D ≤ i by omega]
  · simp [h, show D ≤ i by omega, show D + (i - D) = i by omega]

theorem up_iterate (k D : ℕ) : ∀ t, (up k D)^[t] = up (t * k) D
  | 0 => by funext v; rw [Nat.zero_mul, up_zero]; rfl
  | t + 1 => by funext v; rw [Function.iterate_succ_apply', up_iterate k D t, up_up]; congr 1; ring

/-! ## The operations of a round -/

def readsAll (w v : ℕ) : List Op → Pos → Bool
  | [], _ => true
  | op :: c, p => reads w v p op && readsAll w v c (op.next p)

theorem readsAll_right {w v : ℕ} {c : List Op} : ∀ {p : Pos}, readsAll w v c p = true → Reads w v c p := by
  induction c with
  | nil => exact fun _ => trivial
  | cons op c ih => intro p h; rw [readsAll, Bool.and_eq_true] at h; exact ⟨h.1, ih h.2⟩

theorem marks_up {D k : ℕ} {c : List Op} : ∀ {p : Pos}, (after c p).dets + k ≤ D → Marks (up k D) D k c p := by
  induction c with
  | nil => exact fun _ => trivial
  | cons op c ih =>
    intro p h
    have h : (after c (op.next p)).dets + k ≤ D := h
    have more : ∀ (c : List Op) (p : Pos), p.dets ≤ (after c p).dets := fun c => by
      induction c with
      | nil => exact fun _ => le_rfl
      | cons op c ih => exact fun p => le_trans (by cases op <;> simp [Op.next]) (ih (op.next p))
    refine ⟨?_, ih h⟩
    cases op with
    | detector ks =>
      have := more c (Op.next (.detector ks) p)
      simp only [Op.next] at this h
      exact up_detector (by omega)
    | observable j ks P => exact up_observable k D j
    | _ => trivial

def isDetector : Op → Bool
  | .detector _ => true
  | _ => false

theorem marks_none {D k l : ℕ} {c : List Op} : ∀ {p : Pos}, (∀ op ∈ c, isDetector op = false) → Marks (up k D) D l c p := by
  induction c with
  | nil => exact fun _ => trivial
  | cons op c ih =>
    intro p h
    simp only [List.mem_cons, forall_eq_or_imp] at h
    refine ⟨?_, ih h.2⟩
    cases op with
    | detector ks => simp [isDetector] at h
    | observable j ks P => exact up_observable k D j
    | _ => trivial

/-! ## From numbers to sets -/

/-- The sets in a number. -/
def setsOf (w n a : ℕ) : Sets := ⟨Array.ofFn fun q : Fin n => got w a q⟩

theorem setsOf_shows {w n a : ℕ} (h : a < 2 ^ (n * w)) : Shows w a (setsOf w n a) := fun q => by
  by_cases hq : q < n
  · simp [Sets.get, setsOf, hq]
  · have : a < 2 ^ (q * w) := h.trans_le (Nat.pow_le_pow_right (by omega) (Nat.mul_le_mul_right w (by omega)))
    rw [got, Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt this]
    simp [Sets.get, setsOf, hq]

/-- The three numbers are small enough for `n` qubits and `r` results. -/
def Flat.small (w n r : ℕ) (f : Flat) : Bool := Nat.blt f.x (2 ^ (n * w)) && (Nat.blt f.z (2 ^ (n * w)) && Nat.blt f.recs (2 ^ (r * w)))
def Flat.sens (w n r : ℕ) (f : Flat) : Sens := ⟨setsOf w n f.x, setsOf w n f.z, setsOf w r f.recs⟩

theorem Flat.sens_shows {w n r : ℕ} {f : Flat} (h : f.small w n r = true) : f.Shows w (f.sens w n r) := by
  simp only [Flat.small, Bool.and_eq_true, Nat.blt_eq] at h
  exact ⟨setsOf_shows h.1, setsOf_shows h.2.1, setsOf_shows h.2.2⟩

/-- For all `q < n`, the set `q` of `b` is that of `a`, moved by `k`. -/
def movedAll (w D k n a b : ℕ) : Bool := (List.range n).all fun q => Nat.beq (got w b q) (up k D (got w a q))
/-- The same for the results `u, …, v - 1`, and `m` results later. -/
def movedRecs (w D k m u v a b : ℕ) : Bool := (List.range' u (v - u)).all fun i => Nat.beq (got w b (i + m)) (up k D (got w a i))

theorem movedAll_right {w D k n a b : ℕ} {s t : Sets} (ha : Shows w a s) (hb : Shows w b t) (la : a < 2 ^ (n * w)) (lb : b < 2 ^ (n * w))
    (h : movedAll w D k n a b = true) (q : ℕ) : t.get q = up k D (s.get q) := by
  rw [← ha q, ← hb q]
  by_cases hq : q < n
  · simp only [movedAll, List.all_eq_true, List.mem_range, Nat.beq_eq] at h; exact h q hq
  · have big {a : ℕ} (h : a < 2 ^ (n * w)) : got w a q = 0 := by
      rw [got, Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt (h.trans_le (Nat.pow_le_pow_right (by omega) (Nat.mul_le_mul_right w (by omega)))), Nat.zero_mod]
    rw [big la, big lb, (up_moves k D).zero]

theorem movedRecs_right {w D k m u v a b : ℕ} {s t : Sets} (ha : Shows w a s) (hb : Shows w b t) (h : movedRecs w D k m u v a b = true) (i : ℕ) (h1 : u ≤ i)
    (h2 : i < v) : t.get (i + m) = up k D (s.get i) := by
  rw [← ha i, ← hb (i + m)]
  simp only [movedRecs, List.all_eq_true, List.mem_range'_1, Nat.beq_eq] at h
  exact h i ⟨h1, by omega⟩

/-! ## The check -/

/-- **A loop for the kernel.** -/
structure Turn where
  /-- how many bits a set of outputs has, and how many of them are detectors -/
  width : ℕ
  detectors : ℕ
  qubits : ℕ
  /-- the position before the loop, the first result that a round uses, and the results of one round -/
  first : Pos
  window : ℕ
  results : ℕ
  /-- by how many detectors everything moves in one round, and how many of them stand in the round: all, or none if they stand behind the loop -/
  shift : ℕ
  marks : ℕ
  /-- what errors before a round flip, and what errors after it flip -/
  start : Flat
  next : Flat
  /-- the table of one round -/
  table : List Fault

namespace Turn
variable (T : Turn)

/-- The kernel goes back through one round, whose lines do `c`, and comes from `next` to `start`.  On the way it compares the table. -/
def back (round : List Noisy) (c : List Step) : Bool := match walk T.width T.detectors (places c T.first []).1 [⟨T.next, {}, []⟩] with
  | none => false
  | some l => Nat.beq (l.headD {}).before.x T.start.x && (Nat.beq (l.headD {}).before.z T.start.z &&
    (movedRecs T.width T.detectors 0 0 T.window T.first.recs (l.headD {}).before.recs T.start.recs && rowsAre T.width T.qubits l 0 (sources round) 0 T.table))

/-- One round: `round` are its lines with their noise, and `c` is what they do. -/
def ok (round : List Noisy) (c : List Step) : Bool :=
  decide (after (allOps c) T.first = ⟨T.first.recs + T.results, T.first.dets + T.marks⟩) && (readsAll T.window (T.first.recs + T.results) (allOps c) T.first &&
  (T.start.small T.width T.qubits (T.first.recs + T.results) && (T.next.small T.width T.qubits (T.first.recs + T.results) &&
  (movedAll T.width T.detectors T.shift T.qubits T.start.x T.next.x && (movedAll T.width T.detectors T.shift T.qubits T.start.z T.next.z &&
  (movedRecs T.width T.detectors T.shift T.results T.window T.first.recs T.start.recs T.next.recs &&
  ((Nat.beq T.marks T.shift || (allOps c).all fun op => !isDetector op) &&
  (Nat.beq (clean round).length c.length && ((sources round).all (·.among c.length) && T.back round c)))))))))

/-- After `n` rounds, the errors flip what `e` says. -/
def ends (n : ℕ) (e : Flat) : Bool :=
  Nat.blt e.x (2 ^ (T.qubits * T.width)) && (Nat.blt e.z (2 ^ (T.qubits * T.width)) && (decide (T.first.dets + n * T.marks ≤ T.detectors) &&
  (movedAll T.width T.detectors (n * T.shift) T.qubits T.start.x e.x && (movedAll T.width T.detectors (n * T.shift) T.qubits T.start.z e.z &&
  (movedRecs T.width T.detectors (n * T.shift) (n * T.results) T.window T.first.recs T.start.recs e.recs &&
  (List.range n).all fun u => movedRecs T.width T.detectors (u * T.shift) (u * T.results) T.window (T.window + T.results) T.next.recs e.recs)))))

/-- The table of `n` rounds. -/
def tables (n : ℕ) : List Fault := (List.range n).flatMap fun u => T.table.map (·.moved (up (u * T.shift) T.detectors))

variable {T}

/-- `walk_right`, if an error after the lines flips what `e` says. -/
theorem walk_seen {w D : ℕ} {e : Found} {s : Sens} (he : e.Shows w ⟨s, {}, []⟩) {c : List Step} : ∀ {p : Pos} {r : List (Step × Pos)} {l : List Found},
    walk w D (places c p r).1 [e] = some l → ∃ m, List.Forall₂ (Found.Shows w) m (seen D c p s ++ [⟨s, {}, []⟩]) ∧ walk w D r m = some l := by
  induction c with
  | nil => exact fun {p r l} h => ⟨[e], .cons he .nil, h⟩
  | cons a c ih =>
    intro p r l h
    have : (Nat.beq p.recs p.recs && Nat.beq p.dets p.dets) = true := by simp
    rw [places, this, cond_true] at h
    obtain ⟨m, hm, h⟩ := ih h
    rw [walk] at h
    simp only [Bool.cond_eq_ite] at h
    split_ifs at h with ok
    simp only [Bool.and_eq_true] at ok
    have hd := head_shows hm
    rw [seen_head D c _ ⟨s, {}, []⟩] at hd
    obtain ⟨-, b2, -⟩ := goFlat_right hd ok.1
    obtain ⟨a1, a2, -⟩ := goFlat_right b2 ok.2.1
    exact ⟨_, .cons ⟨a2, b2, a1⟩ hm, h⟩

theorem right {round : List Noisy} {c : List Step} (ok : T.ok round c = true) {n : ℕ} {e : Flat} (ends : T.ends n e = true) {s : Sens} (he : e.Shows T.width s)
    {x : Seen} (hx : x.before = s) (l : List Seen) (r : ℕ) : rowsOf (seen T.detectors (List.replicate n c).flatten T.first s ++ x :: l) 0 (sources (List.replicate n round).flatten) r =
      T.tables n := by
  simp only [Turn.ok, Bool.and_eq_true, decide_eq_true_eq, Nat.beq_eq] at ok
  obtain ⟨size, reads, s1, s2, x, z, recs, det, lines, among, ok⟩ := ok
  unfold Turn.back at ok
  split at ok
  · cases ok
  rename_i f hf
  simp only [Bool.and_eq_true, Nat.beq_eq] at ok
  obtain ⟨bx, bz, br, rows⟩ := ok
  obtain ⟨start, h1⟩ : ∃ s, T.start.Shows T.width s := ⟨_, Flat.sens_shows s1⟩
  obtain ⟨next, h2⟩ : ∃ s, T.next.Shows T.width s := ⟨_, Flat.sens_shows s2⟩
  simp only [Flat.small, Bool.and_eq_true, Nat.blt_eq] at s1 s2
  obtain ⟨m, hm, e'⟩ := walk_seen (e := ⟨T.next, {}, []⟩) ⟨h2, .empty, rfl⟩ hf
  obtain rfl : m = f := Option.some.inj e'
  have hb := head_shows hm
  rw [seen_head _ _ _ ⟨next, {}, []⟩] at hb
  have L : Loop (up T.shift T.detectors) T.detectors T.window T.results T.marks (allOps c) T.first start next := by
    refine ⟨size, readsAll_right reads, ⟨movedAll_right h1.x h2.x s1.1 s2.1 x, movedAll_right h1.z h2.z s1.2.1 s2.2.1 z, movedRecs_right h1.recs h2.recs recs⟩, ?_⟩
    refine ⟨fun q => ?_, fun q => ?_, fun i i1 i2 => ?_⟩
    · rw [← h1.x q, ← bx, hb.x q]; rfl
    · rw [← h1.z q, ← bz, hb.z q]; rfl
    · exact (movedRecs_right hb.recs h1.recs br i i1 i2).trans (up_zero _ _)
  simp only [Turn.ends, Bool.and_eq_true, decide_eq_true_eq, Nat.blt_eq, List.all_eq_true, List.mem_range] at ends
  obtain ⟨e1, e2, fits, ex, ez, er, old⟩ := ends
  have D' : (after (allOps c) T.first).dets = T.first.dets + T.marks := by rw [size]
  have := L.table (up_moves _ _) (round := round) lines among (s := s) hx l r n 0 (fun u hu => by
      rw [up_iterate]
      rcases Bool.or_eq_true _ _ ▸ det with det | det
      · rw [← Nat.beq_eq.mp det] at *
        refine marks_up ?_
        rw [D']
        have := Nat.mul_le_mul_right T.marks (show u + 1 ≤ n by omega)
        rw [Nat.succ_mul] at this; omega
      · exact marks_none fun op h => by simpa using List.all_eq_true.1 det op h) (by
    rw [Nat.zero_add, up_iterate]
    exact ⟨movedAll_right h1.x he.x s1.1 e1 ex, movedAll_right h1.z he.z s1.2.1 e2 ez, movedRecs_right h1.recs he.recs er⟩) fun u _ hu i i1 i2 => by
      rw [up_iterate]; exact movedRecs_right h2.recs he.recs (old u (by omega)) i i1 i2
  simp only [Nat.zero_mul, Nat.add_zero] at this
  refine this.trans ?_
  rw [← List.range_eq_range', (rowsAre_right hm rows).2]
  exact List.flatMap_congr fun u _ => by rw [up_iterate]
end Turn
end LogicalQ.Noise
