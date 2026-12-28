import LogicalQ.EachRound
import LogicalQ.NoiseLoops
/-!
# The table of a loop is the table of one round

`Loop.rounds` says what the errors in a loop flip.  Here this becomes a sentence about tables: the rows for `n` rounds are the rows for one round, moved
`0, 1, …, n - 1` times (`Loop.table`).  So the kernel makes the table of one round, whatever `n` is.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerCore.Clifford

/-! ## What single errors flip, if something comes after the lines -/

/-- `look` for the lines `c`, if an error after them flips what `e` says. -/
def seen (D : ℕ) : List Step → Pos → Sens → List Seen
  | [], _, _ => []
  | s :: c, p, e =>
    let q := after s.first p
    let later := (goBack D (allOps c) (after s.second q) e).2
    let inside := (goBack D s.second q later).2
    let r := goBack D s.first p inside
    ⟨r.2, inside, r.1⟩ :: seen D c (after s.second q) e

theorem allOps_append (a b : List Step) : allOps (a ++ b) = allOps a ++ allOps b := List.flatMap_append ..

theorem seen_length (D : ℕ) (c : List Step) : ∀ p e, (seen D c p e).length = c.length := by
  induction c with
  | nil => exact fun _ _ => rfl
  | cons s c ih => exact fun p e => congrArg (· + 1) (ih _ e)

/-- The errors before the first line, if `x` is about what comes after the lines. -/
theorem seen_head (D : ℕ) (c : List Step) (p : Pos) (x : Seen) (l : List Seen) :
    ((seen D c p x.before ++ x :: l).headD {}).before = (goBack D (allOps c) p x.before).2 := by
  cases c with
  | nil => rfl
  | cons s c => rw [allOps_cons, goBack_append, goBack_append]; rfl

theorem look_seen (D : ℕ) (c : List Step) : ∀ p, look D c p = seen D c p {} ++ [⟨{}, {}, []⟩] := by
  induction c with
  | nil => exact fun _ => rfl
  | cons s c ih => intro p; rw [look, ih, seen_head D c _ ⟨{}, {}, []⟩]; rfl

theorem seen_append (D : ℕ) (a b : List Step) (e : Sens) : ∀ p, seen D (a ++ b) p e =
    seen D a p (goBack D (allOps b) (after (allOps a) p) e).2 ++ seen D b (after (allOps a) p) e := by
  induction a with
  | nil => exact fun _ => rfl
  | cons s a ih =>
    intro p
    have q : after (allOps (s :: a)) p = after (allOps a) (after s.second (after s.first p)) := by rw [allOps_cons, after_append, after_append]
    rw [List.cons_append, seen, ih, allOps_append, goBack_append, q]; rfl

/-! ## The same at a later place -/

/-- Each error at this line flips what the same error flips at the other one, moved by `φ`. -/
structure Seen.Moved (φ : ℕ → ℕ) (a b : Seen) : Prop where
  before : (∀ q, b.before.x.get q = φ (a.before.x.get q)) ∧ ∀ q, b.before.z.get q = φ (a.before.z.get q)
  inside : (∀ q, b.inside.x.get q = φ (a.inside.x.get q)) ∧ ∀ q, b.inside.z.get q = φ (a.inside.z.get q)
  results : b.results = a.results.map φ

theorem Reads.left {w v : ℕ} {a b : List Op} : ∀ {p : Pos}, Reads w v (a ++ b) p → Reads w v a p ∧ Reads w v b (after a p) := by
  induction a with
  | nil => exact fun h => ⟨trivial, h⟩
  | cons op a ih => exact fun h => ⟨⟨h.1, (ih h.2).1⟩, (ih h.2).2⟩

theorem Marks.left {φ : ℕ → ℕ} {D k : ℕ} {a b : List Op} : ∀ {p : Pos}, Marks φ D k (a ++ b) p → Marks φ D k a p ∧ Marks φ D k b (after a p) := by
  induction a with
  | nil => exact fun h => ⟨trivial, h⟩
  | cons op a ih => exact fun h => ⟨⟨h.1, (ih h.2).1⟩, (ih h.2).2⟩

theorem seen_moved {φ : ℕ → ℕ} (hφ : Moves φ) {D w v m k : ℕ} {e e' : Sens} (h : Moved φ w v m e e') {c : List Step} : ∀ {p : Pos}, Reads w v (allOps c) p →
    Marks φ D k (allOps c) p → List.Forall₂ (Seen.Moved φ) (seen D c p e) (seen D c ⟨p.recs + m, p.dets + k⟩ e') := by
  induction c with
  | nil => exact fun _ _ => .nil
  | cons s c ih =>
    intro p r d
    rw [allOps_cons] at r d
    obtain ⟨r1, r⟩ := r.left; obtain ⟨r2, r3⟩ := r.left
    obtain ⟨d1, d⟩ := d.left; obtain ⟨d2, d3⟩ := d.left
    have q1 := after_moved s.first p m k
    have q2 := after_moved s.second (after s.first p) m k
    obtain ⟨-, h3⟩ := goBack_moved hφ h r3 d3
    obtain ⟨-, h2⟩ := goBack_moved hφ h3 r2 d2
    obtain ⟨g, h1⟩ := goBack_moved hφ h2 r1 d1
    simp only [seen, q1, q2]
    exact .cons ⟨⟨h1.x, h1.z⟩, ⟨h2.x, h2.z⟩, g⟩ (ih r3 d3)

/-! ## The rows -/

/-- The same errors with the same probabilities, and what they flip is moved. -/
def Fault.moved (φ : ℕ → ℕ) (f : Fault) : Fault := { f with sets := f.sets.map fun x => (φ x.1, x.2) }

/-- The source is in one of the first `n` lines, or before the line that comes after them.  It has no report. -/
def Source.among (n : ℕ) : Source → Bool
  | .fault gap .. => if gap.inside then decide (gap.line < n) else decide (gap.line ≤ n)
  | .wrong line .. => decide (line < n)
  | .pair gap _ line .. => decide (gap.inside = false ∧ gap.line ≤ n ∧ line < n)
  | .erased .. => false

theorem flipsOf_moved {φ : ℕ → ℕ} (hφ : Moves φ) {s s' : Sens} (x : ∀ q, s'.x.get q = φ (s.x.get q)) (z : ∀ q, s'.z.get q = φ (s.z.get q)) (word : List Letter)
    (qs : List ℕ) : flipsOf s' word qs = φ (flipsOf s word qs) := by
  unfold flipsOf
  induction word.zip qs with
  | nil => exact hφ.zero.symm
  | cons a l ih =>
    have h : ∀ a b, φ (a ^^^ b) = φ a ^^^ φ b := hφ
    simp only [List.foldr_cons, ih]
    cases a.1 <;> simp [x, z, h]

section
variable {φ : ℕ → ℕ} {one b : List Seen} {last last' : Seen} {l l' : List Seen}

theorem forall₂_getD {α β : Type*} {R : α → β → Prop} {a : List α} {b : List β} (h : List.Forall₂ R a b) {i : ℕ} (hi : i < a.length) (x : α) (y : β) :
    R (a.getD i x) (b.getD i y) := by
  induction h generalizing i with
  | nil => simp at hi
  | cons r _ ih =>
    cases i with
    | zero => exact r
    | succ i => exact ih (by simpa using hi)

theorem Source.seen_moved (hφ : Moves φ) (h : List.Forall₂ (Seen.Moved φ) one b)
    (hl : (∀ q, last'.before.x.get q = φ (last.before.x.get q)) ∧ ∀ q, last'.before.z.get q = φ (last.before.z.get q)) {s : Source}
    (hs : s.among one.length = true) (r r' : ℕ) : s.seen (b ++ last' :: l') 0 r' = (s.seen (one ++ last :: l) 0 r).moved φ := by
  have len := h.length_eq
  have line {i : ℕ} (hi : i < one.length) : Seen.Moved φ ((one ++ last :: l).getD i {}) ((b ++ last' :: l').getD i {}) := by
    have e1 : (one ++ last :: l).getD i {} = one.getD i {} := by simp [List.getD_eq_getElem?_getD, List.getElem?_append, hi]
    have e2 : (b ++ last' :: l').getD i {} = b.getD i {} := by simp [List.getD_eq_getElem?_getD, List.getElem?_append, ← len, hi]
    rw [e1, e2]; exact forall₂_getD h hi _ _
  have before {i : ℕ} (hi : i ≤ one.length) : (∀ q, ((b ++ last' :: l').getD i {}).before.x.get q = φ (((one ++ last :: l).getD i {}).before.x.get q)) ∧
      ∀ q, ((b ++ last' :: l').getD i {}).before.z.get q = φ (((one ++ last :: l).getD i {}).before.z.get q) := by
    rcases hi.lt_or_eq with hi | rfl
    · exact (line hi).before
    · have e1 : (one ++ last :: l).getD one.length {} = last := by simp [List.getD_eq_getElem?_getD]
      have e2 : (b ++ last' :: l').getD one.length {} = last' := by rw [len]; simp [List.getD_eq_getElem?_getD]
      rw [e1, e2]; exact hl
  have result {i : ℕ} (hi : i < one.length) (k : ℕ) : Seen.result (b ++ last' :: l') i k = φ (Seen.result (one ++ last :: l) i k) := by
    rw [Seen.result, Seen.result, (line hi).results]
    generalize ((one ++ last :: l).getD i {}).results = v
    rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_map]
    cases v[k]? <;> simp [hφ.zero]
  cases s with
  | fault gap qs most outcomes =>
    obtain ⟨i, inside⟩ := gap
    simp only [Source.seen, Fault.moved, List.map_map, Function.comp_def, Nat.shiftLeft_zero, Seen.at_line]
    cases inside with
    | true =>
      have g := (line (by simpa [Source.among] using hs)).inside
      simp only [if_true, flipsOf_moved hφ g.1 g.2]
    | false =>
      have g := before (by simpa [Source.among] using hs)
      simp only [Bool.false_eq_true, if_false, flipsOf_moved hφ g.1 g.2]
  | wrong i k p =>
    simp only [Source.seen, Fault.moved, List.map_cons, List.map_nil, Nat.shiftLeft_zero, result (of_decide_eq_true hs)]
  | pair gap qs i k p =>
    obtain ⟨j, inside⟩ := gap
    have hs := of_decide_eq_true hs
    obtain ⟨rfl, h1, h2⟩ := hs
    have g := before h1
    simp only [Source.seen, Fault.moved, List.map_append, List.map_map, Function.comp_def, Nat.shiftLeft_zero, Seen.at_line, Bool.false_eq_true, if_false,
      flipsOf_moved hφ g.1 g.2, result h2, hφ _ _]
  | erased => simp [Source.among] at hs

/-- The same source later in the circuit. -/
theorem Source.seen_later (a l : List Seen) (m r : ℕ) (s : Source) : (s.later a.length).seen (a ++ l) m r = s.seen l m r := by
  have get (i : ℕ) : (a ++ l).getD (i + a.length) {} = l.getD i {} := by
    rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_append_right (by omega), Nat.add_sub_cancel]
  have gap (g : Gap) : Seen.at (a ++ l) (g.later a.length) = Seen.at l g := by simp only [Seen.at, Gap.later, get]
  have result (i k : ℕ) : Seen.result (a ++ l) (i + a.length) k = Seen.result l i k := by simp only [Seen.result, get]
  cases s <;> simp only [Source.later, Source.seen, gap, result]

theorem rowsOf_moved (hφ : Moves φ) (h : List.Forall₂ (Seen.Moved φ) one b)
    (hl : (∀ q, last'.before.x.get q = φ (last.before.x.get q)) ∧ ∀ q, last'.before.z.get q = φ (last.before.z.get q)) {S : List Source}
    (hS : S.all (·.among one.length) = true) (r r' : ℕ) : rowsOf (b ++ last' :: l') 0 S r' = (rowsOf (one ++ last :: l) 0 S r).map (·.moved φ) := by
  induction S generalizing r r' with
  | nil => rfl
  | cons s S ih =>
    simp only [List.all_cons, Bool.and_eq_true] at hS
    rw [rowsOf, rowsOf, List.map_cons, Source.seen_moved hφ h hl hS.1 r r', ih hS.2]
end

theorem Source.next_later (k r : ℕ) (s : Source) : (s.later k).next r = s.next r := by cases s <;> rfl

theorem rowsOf_later (a l : List Seen) (m : ℕ) (S : List Source) : ∀ r, rowsOf (a ++ l) m (S.map (·.later a.length)) r = rowsOf l m S r := by
  induction S with
  | nil => exact fun _ => rfl
  | cons s S ih => intro r; rw [List.map_cons, rowsOf, rowsOf, Source.seen_later, Source.next_later, ih]

theorem rowsOf_append (l : List Seen) (m : ℕ) {S S' : List Source} {n : ℕ} (hS : S.all (·.among n) = true) (r : ℕ) :
    rowsOf l m (S ++ S') r = rowsOf l m S r ++ rowsOf l m S' r := by
  induction S with
  | nil => rfl
  | cons s S ih =>
    simp only [List.all_cons, Bool.and_eq_true] at hS
    have e : s.next r = r := by cases s <;> first | rfl | simp [Source.among] at hS
    rw [List.cons_append, rowsOf, rowsOf, e, ih hS.2]; rfl

/-! ## The loop -/

theorem allOps_rounds (c : List Step) (n : ℕ) : allOps (List.replicate n c).flatten = rounds (allOps c) n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [List.replicate_succ, List.flatten_cons, allOps_append, ih, rounds, rounds, List.replicate_succ, List.flatten_cons]

/-- **The table of a loop.**  `round` are the lines of one round with their noise, and `c` is what they do.  The invariant of the loop is `L`.  The errors
after the loop flip what `s` says.  Then the table of `n` rounds is the table of round 0, moved `t, t + 1, …, t + n - 1` times. -/
theorem Loop.table {φ : ℕ → ℕ} (hφ : Moves φ) {D w m k : ℕ} {c : List Step} {p : Pos} {start next : Sens} (L : Loop φ D w m k (allOps c) p start next)
    {round : List Noisy} (lines : (clean round).length = c.length) (inside : (sources round).all (·.among c.length) = true) {s : Sens} {x : Seen} (hx : x.before = s)
    (l : List Seen) (r : ℕ) :
    ∀ n t, (∀ u < t + n, Marks φ^[u] D (u * k) (allOps c) p) → Moved φ^[t + n] w p.recs ((t + n) * m) start s →
      (∀ u, t ≤ u → u < t + n → ∀ i, w ≤ i → i < w + m → s.recs.get (i + u * m) = φ^[u] (next.recs.get i)) →
      rowsOf (seen D (List.replicate n c).flatten ⟨p.recs + t * m, p.dets + t * k⟩ s ++ x :: l) 0 (sources (List.replicate n round).flatten) r =
        (List.range' t n).flatMap fun u => (rowsOf (seen D c p next ++ [⟨next, {}, []⟩]) 0 (sources round) 0).map (·.moved φ^[u]) := by
  intro n
  induction n with
  | zero => intro t _ _ _; rfl
  | succ n ih =>
    intro t d h old
    have e1 : p.recs + m + t * m = p.recs + (t + 1) * m := by ring
    have e2 : p.dets + k + t * k = p.dets + (t + 1) * k := by ring
    have h' : Moved φ^[t + 1 + n] w p.recs ((t + 1 + n) * m) start s := by rw [show t + 1 + n = t + (n + 1) by omega]; exact h
    have rest := ih (t + 1) (fun u hu => d u (by omega)) h' fun u h1 h2 => old u (by omega) (by omega)
    obtain ⟨-, r2⟩ := L.rounds hφ n (t + 1) (fun u hu => d u (by omega)) h' fun u h1 h2 => old u (by omega) (by omega)
    have here := L.moved_here r2 fun i hi c1 => by
      rw [goBack_below (L.reads_rounds n (t + 1)) _ (by nlinarith), old t le_rfl (by omega) i hi c1]
    have split := seen_append D c (List.replicate n c).flatten s ⟨p.recs + t * m, p.dets + t * k⟩
    rw [after_moved, L.size] at split
    simp only [e1, e2, allOps_rounds] at split
    rw [List.replicate_succ, List.flatten_cons, split, List.replicate_succ, List.flatten_cons, sources_append, rowsOf_append _ _ inside, List.range'_succ,
      List.flatMap_cons, ← rest, List.append_assoc]
    set s' := (goBack D (Noise.rounds (allOps c) n) ⟨p.recs + (t + 1) * m, p.dets + (t + 1) * k⟩ s).2 with hs
    set tail := seen D (List.replicate n c).flatten ⟨p.recs + (t + 1) * m, p.dets + (t + 1) * k⟩ s ++ x :: l with ht
    have moved := seen_moved (hφ.iterate t) here L.reads (d t (by omega))
    congr 1
    · obtain ⟨a, tail', e⟩ : ∃ a tail', tail = a :: tail' := List.exists_cons_of_ne_nil (by rw [ht]; simp)
      have head : a.before = s' := by
        have := seen_head D (List.replicate n c).flatten ⟨p.recs + (t + 1) * m, p.dets + (t + 1) * k⟩ x l
        rw [hx, ← ht, e, allOps_rounds] at this; exact this
      rw [e]
      refine rowsOf_moved (hφ.iterate t) moved (last := ⟨next, {}, []⟩) ?_ (by rw [seen_length]; exact inside) 0 r
      rw [head]; exact ⟨here.x, here.z⟩
    · have len : (seen D c ⟨p.recs + t * m, p.dets + t * k⟩ s').length = (clean round).length := by rw [seen_length, lines]
      rw [sources_later, ← len, rowsOf_later]
end LogicalQ.Noise
