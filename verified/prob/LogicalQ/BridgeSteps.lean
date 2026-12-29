import LogicalQ.Experiment
/-!
# The operations of a memory with any number of rounds

The time steps of `m.program (k + 1)` are three parts: the preparation, `k` times the same steps, and the last ones.  So the kernel finds the operations and the results of each part once, and
here is what they are for every `k`.
-/
namespace LogicalQ
open ScalerCore.Clifford (Op)
variable {n : ℕ}

/-! ## Commands that do not change when they come later -/

/-- The condition is not about results with a fixed number. -/
def Cond.still : Cond → Bool
  | .sum m => Nat.beq m 0
  | .back _ => true
  | .not e => e.still
  | .and e f | .or e f | .xor e f => e.still && f.still
def Circuit.still : Circuit n → Bool
  | .seq c d => c.still && d.still
  | .ite e c d => e.still && (c.still && d.still)
  | _ => true
theorem Cond.later_still {e : Cond} (h : e.still = true) (N : ℕ) : e.later N = e := by
  induction e with
  | sum m => simp only [Cond.still, Nat.beq_eq] at h; subst h; simp [Cond.later]
  | back k => rfl
  | not e ih => exact congrArg Cond.not (ih h)
  | _ e f ih ih' => simp only [Cond.still, Bool.and_eq_true] at h; simp only [Cond.later, ih h.1, ih' h.2]
theorem Circuit.later_still {c : Circuit n} (h : c.still = true) (N : ℕ) : c.later N = c := by
  induction c with
  | seq c d ih ih' => simp only [Circuit.still, Bool.and_eq_true] at h; simp only [Circuit.later, ih h.1, ih' h.2]
  | ite e c d ih ih' => simp only [Circuit.still, Bool.and_eq_true] at h; simp only [Circuit.later, Cond.later_still h.1, ih h.2.1, ih' h.2.2]
  | _ => rfl

/-! ## Operations after other results -/

/-- The same result after `K` more measurements -/
def Result.after (K : ℕ) : Result → Result
  | .number i => .number (K + i)
  | r => r
/-- No decision is about a result: the only one is in a preparation. -/
def Circuit.loose : Circuit n → Bool
  | .seq c d => (prepared (.seq c d)).isSome || (Circuit.seq c d).gates.isSome || (c.loose && d.loose)
  | .ite _ _ _ => false
  | _ => true
theorem Result.after_after (a b : ℕ) (r : Result) : (r.after a).after b = r.after (b + a) := by cases r <;> simp [Result.after, Nat.add_assoc]
theorem Result.after_zero (r : Result) : r.after 0 = r := by cases r <;> simp [Result.after]

/-- **Its operations and its results are the same**, whatever was measured before. -/
theorem Circuit.ops_loose {c : Circuit n} (h : c.loose = true) (s : List Result) (k : ℕ) : c.ops s k = (c.ops [] 0).map fun x => (x.1, x.2.1.map (·.after k) ++ s, k + x.2.2) := by
  induction c generalizing s k with
  | skip => simp [Circuit.ops]
  | abort => rfl
  | rot p => simp [Circuit.ops, Function.comp_def]
  | meas p => simp only [Circuit.ops]; split_ifs <;> simp [Function.comp_def, Result.after]
  | ite e c d => cases h
  | seq c d ih ih' =>
    simp only [Circuit.loose, Bool.or_eq_true, Bool.and_eq_true] at h
    simp only [Circuit.ops]
    cases hp : prepared (.seq c d) with
    | some q => simp [Result.after]
    | none => cases hg : (Circuit.seq c d).gates with
      | some l => simp
      | none =>
        rw [hp, hg] at h
        simp only [Option.isSome_none, Bool.false_eq_true, or_self, false_or] at h
        simp only [ih h.1 s k]
        cases c.ops [] 0 with
        | none => rfl
        | some x =>
          simp only [Option.map_some, Option.bind_some, ih' h.2 (x.2.1.map (·.after k) ++ s) (k + x.2.2), ih' h.2 x.2.1 x.2.2, Option.map_map]
          cases d.ops [] 0 with
          | none => rfl
          | some y => simp [Result.after_after, Function.comp_def, Nat.add_assoc]

/-- The same for time steps -/
theorem opsOf_loose : ∀ {l : List (Circuit n)}, l.all Circuit.loose = true → ∀ s k, opsOf l s k = (opsOf l [] 0).map fun x => (x.1, x.2.1.map (·.after k) ++ s, k + x.2.2)
  | [], _, s, k => by simp [opsOf]
  | c :: l, h, s, k => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    simp only [opsOf, Circuit.ops_loose h.1 s k]
    cases c.ops [] 0 with
    | none => rfl
    | some x =>
      simp only [Option.map_some, Option.bind_some, opsOf_loose h.2 (x.2.1.map (·.after k) ++ s) (k + x.2.2), opsOf_loose h.2 x.2.1 x.2.2, Option.map_map]
      cases opsOf l [] 0 with
      | none => rfl
      | some y => simp [Result.after_after, Function.comp_def, Nat.add_assoc]
theorem opsOf_append (l l' : List (Circuit n)) (s : List Result) (k : ℕ) : opsOf (l ++ l') s k = (opsOf l s k).bind fun x => (opsOf l' x.2.1 x.2.2).map fun y => (x.1 ++ y.1, y.2) := by
  induction l generalizing s k with
  | nil => simp [opsOf]
  | cons c l ih =>
    simp only [List.cons_append, opsOf, Option.bind_assoc]
    refine Option.bind_congr fun x _ => ?_
    rw [ih, Option.map_bind, Option.bind_map]
    refine Option.bind_congr fun y _ => ?_
    simp [Function.comp_def]

/-! ## The parts of a memory in time -/

namespace Memory
variable (m : Memory n)
/-- The commands of a round before its first `tick`, and those after it -/
def pre : List (Option (Circuit n)) := m.roundTime.takeWhile Option.isSome
def post : List (Option (Circuit n)) := (m.roundTime.dropWhile Option.isSome).tail
def part1 : List (Circuit n) := cut (m.startTime ++ m.pre)
def part2 : List (Circuit n) := cut (m.post ++ m.pre)
def part3 : List (Circuit n) := cut (m.post ++ m.finishTime)
/-- A round has a `tick` in it and none after it, and no command is about a result with a fixed number. -/
def regular : Bool := !m.between && (decide (m.roundTime = m.pre ++ none :: m.post) && ((m.roundTime ++ m.finishTime).all fun c => c.all Circuit.still))
variable {m}

theorem cut_ne : ∀ x : List (Option (Circuit n)), cut x ≠ []
  | [] => by simp [cut]
  | none :: x => by simp [cut]
  | some c :: x => by rw [cut]; split <;> simp
theorem cut_none : ∀ x y : List (Option (Circuit n)), cut (x ++ none :: y) = cut x ++ cut y
  | [], y => rfl
  | none :: x, y => by rw [List.cons_append, cut, cut, cut_none x y]; rfl
  | some c :: x, y => by
    rw [List.cons_append, cut, cut, cut_none x y]
    cases h : cut x with
    | nil => exact absurd h (cut_ne x)
    | cons d l => rfl
theorem moved_still {l : List (Option (Circuit n))} (h : l.all (fun c => c.all Circuit.still) = true) (N : ℕ) : moved N l = l := by
  refine (List.map_congr_left fun c hc => ?_).trans (List.map_id l)
  cases c with
  | none => rfl
  | some c => exact congrArg some (Circuit.later_still (by simpa using List.all_eq_true.1 h _ hc) N)

/-- **The time steps of `k + 1` rounds** -/
theorem steps_parts (h : m.regular = true) (k : ℕ) : m.steps (k + 1) = m.part1 ++ ((List.replicate k m.part2).flatten ++ m.part3) := by
  simp only [regular, Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at h
  obtain ⟨between, round, still⟩ := h
  rw [List.all_append, Bool.and_eq_true] at still
  have rounds : ∀ k, ((List.range k).flatMap fun r => (if m.between && 0 < r then [none] else []) ++ moved (m.before r) m.roundTime) = (List.replicate k m.roundTime).flatten := fun k => by
    induction k with
    | zero => rfl
    | succ k ih => rw [List.range_succ, List.flatMap_append, ih, List.replicate_succ', List.flatten_append]; simp [between, moved_still still.1]
  have go : ∀ (k : ℕ) (u : List (Option (Circuit n))), cut (u ++ (List.replicate (k + 1) (m.pre ++ none :: m.post)).flatten ++ m.finishTime) =
      cut (u ++ m.pre) ++ ((List.replicate k m.part2).flatten ++ m.part3) := by
    intro k
    induction k with
    | zero =>
      intro u
      have : u ++ (List.replicate (0 + 1) (m.pre ++ none :: m.post)).flatten ++ m.finishTime = (u ++ m.pre) ++ none :: (m.post ++ m.finishTime) := by simp
      rw [this, cut_none]; simp [part3]
    | succ k ih =>
      intro u
      have : u ++ (List.replicate (k + 1 + 1) (m.pre ++ none :: m.post)).flatten ++ m.finishTime =
          (u ++ m.pre) ++ none :: (m.post ++ (List.replicate (k + 1) (m.pre ++ none :: m.post)).flatten ++ m.finishTime) := by simp [List.replicate_succ]
      rw [this, cut_none, ih]; simp [part2, List.replicate_succ]
  rw [steps, rounds, moved_still still.2, round]
  exact go k m.startTime

/-! ## The operations and the results of all rounds -/

/-- What a part does alone: its operations, its results from the first one on, and how many measurements it has. -/
structure Did where
  ops : List (List Op)
  results : List Result
  size : ℕ
/-- `l` alone, after the results `s` -/
def does (l : List (Circuit n)) (s : List Result) : Option Did := (opsOf l s 0).map fun x => ⟨x.1, x.2.1.reverse, x.2.2⟩

/-- The results of all parts, from the first one on, if there are `K` measurements before -/
def track (K : ℕ) (b c : Did) (k : ℕ) : List Result := ((List.range k).flatMap fun t => b.results.map (·.after (K + t * b.size))) ++ c.results.map (·.after (K + k * b.size))

theorem opsOf_rounds {p q : List (Circuit n)} {b c : Did} (loose : p.all Circuit.loose = true ∧ q.all Circuit.loose = true) (hb : does p [] = some b) (hc : does q [] = some c) :
    ∀ (k : ℕ) (s : List Result) (K : ℕ), ∃ r, opsOf ((List.replicate k p).flatten ++ q) s K = some ((List.replicate k b.ops).flatten ++ c.ops, r, K + k * b.size + c.size) ∧ r.reverse = s.reverse ++ track K b c k := by
  have from' : ∀ {l : List (Circuit n)} {d : Did}, l.all Circuit.loose = true → does l [] = some d → ∀ s K, opsOf l s K = some (d.ops, (d.results.map (·.after K)).reverse ++ s, K + d.size) := by
    intro l d loose hd s K
    obtain ⟨x, hx, rfl⟩ := Option.map_eq_some_iff.1 hd
    rw [opsOf_loose loose, hx]; simp
  intro k
  induction k with
  | zero => intro s K; exact ⟨_, by simpa using from' loose.2 hc s K, by simp [track]⟩
  | succ k ih =>
    intro s K
    obtain ⟨r, h, e⟩ := ih ((b.results.map (·.after K)).reverse ++ s) (K + b.size)
    refine ⟨r, ?_, ?_⟩
    · rw [List.replicate_succ, List.flatten_cons, List.append_assoc, opsOf_append, from' loose.1 hb, Option.bind_some, h, List.replicate_succ, List.flatten_cons]
      simp only [Option.map_some, List.append_assoc]
      rw [show K + b.size + k * b.size + c.size = K + (k + 1) * b.size + c.size by ring]
    · rw [e]
      simp only [track, List.range_succ_eq_map, List.flatMap_cons, List.flatMap_map, List.reverse_append, List.reverse_reverse, List.append_assoc, Nat.zero_mul, Nat.add_zero]
      rw [show K + b.size + k * b.size = K + (k + 1) * b.size by ring]
      simp only [show ∀ t, K + b.size + t * b.size = K + (t + 1) * b.size by intro t; ring]

/-- **What `k + 1` rounds do**, after the values that are known at the beginning -/
theorem opsOf_steps (h : m.regular = true) {s : List Result} {a b c : Did} (loose : m.part2.all Circuit.loose = true ∧ m.part3.all Circuit.loose = true)
    (ha : does m.part1 s = some a) (hb : does m.part2 [] = some b) (hc : does m.part3 [] = some c) (k : ℕ) :
    ∃ r, opsOf (m.steps (k + 1)) s 0 = some (a.ops ++ ((List.replicate k b.ops).flatten ++ c.ops), r, a.size + k * b.size + c.size) ∧ r.reverse = a.results ++ track a.size b c k := by
  obtain ⟨x, hx, rfl⟩ := Option.map_eq_some_iff.1 ha
  obtain ⟨r, h', e⟩ := opsOf_rounds loose hb hc k x.2.1 x.2.2
  refine ⟨r, ?_, e⟩
  rw [steps_parts h, opsOf_append, hx, Option.bind_some, h']; rfl
end Memory

/-! ## Numbers of results -/

/-- The numbers `l` as one number with these bits -/
def sumOf (l : List ℕ) : ℕ := l.foldr (fun i m => 2 ^ i ^^^ m) 0

theorem testBit_sumOf {l : List ℕ} (nodup : l.Nodup) (i : ℕ) : (sumOf l).testBit i = decide (i ∈ l) := by
  induction l with
  | nil => simp [sumOf]
  | cons a l ih =>
    rw [List.nodup_cons] at nodup
    show (2 ^ a ^^^ sumOf l).testBit i = _
    rw [Nat.testBit_xor, ih nodup.2, Nat.testBit_two_pow]
    by_cases e : a = i
    · subst e; simp [nodup.1]
    · simp [e, Ne.symm e]
theorem ones_sumOf {l : List ℕ} (sorted : l.Pairwise (· < ·)) {N : ℕ} (small : ∀ i ∈ l, i < N) : onesOf (sumOf l) N = l := by
  have nodup : l.Nodup := sorted.imp fun h => Nat.ne_of_lt h
  rw [onesOf_eq]
  refine List.Perm.eq_of_pairwise (le := (· < ·)) (fun a b _ _ h h' => absurd (Nat.lt_trans h h') (Nat.lt_irrefl _)) (List.pairwise_lt_range.filter _) sorted ?_
  refine (List.perm_ext_iff_of_nodup (List.nodup_range.filter _) nodup).2 fun i => ?_
  rw [List.mem_filter, testBit_sumOf nodup, List.mem_range, decide_eq_true_eq]
  exact ⟨fun h => h.2, fun h => ⟨small i h, h⟩⟩
theorem sumOf_append (a b : List ℕ) : sumOf (a ++ b) = sumOf a ^^^ sumOf b := by
  induction a with
  | nil => simp [sumOf]
  | cons x a ih => show 2 ^ x ^^^ sumOf (a ++ b) = (2 ^ x ^^^ sumOf a) ^^^ sumOf b; rw [ih, Nat.xor_assoc]

/-- The numbers of the measurements in `x`, if all of them are measurements: `V` are the results from the first one on. -/
def readIn (V : List Result) (x : ℕ) : Option (List ℕ) := if x < 2 ^ V.length then (numbersOf x V.reverse).bind fun y => if y.2 then none else some y.1 else none

theorem onesOf_shift {x v : ℕ} (hx : x < 2 ^ v) (u w : ℕ) : onesOf (x * 2 ^ u) (u + v + w) = (onesOf x v).map (u + ·) := by
  rw [onesOf_eq, onesOf_eq, List.range_add, List.filter_append, List.range_add, List.filter_append]
  have low : (List.range u).filter (x * 2 ^ u).testBit = [] := List.filter_eq_nil_iff.2 fun i hi => by
    rw [Nat.testBit_mul_two_pow]; simp [List.mem_range.1 hi]
  have high : ((List.range w).map (u + v + ·)).filter (x * 2 ^ u).testBit = [] := List.filter_eq_nil_iff.2 fun i hi => by
    obtain ⟨j, -, rfl⟩ := List.mem_map.1 hi
    rw [Nat.testBit_mul_two_pow, Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hx (Nat.pow_le_pow_right (by omega) (by omega)))]; simp
  rw [low, high, List.nil_append, List.append_nil, List.filter_map]
  refine congrArg _ (List.filter_congr fun i _ => ?_)
  simp [Nat.testBit_mul_two_pow]

/-- **A sum of results in one part of all results** -/
theorem numbersOf_window {V : List Result} {x : ℕ} {l : List ℕ} (h : readIn V x = some l) (K : ℕ) (U W s : List Result) (hs : s.reverse = U ++ V.map (·.after K) ++ W) :
    numbersOf (x * 2 ^ U.length) s = some (l.map (K + ·), false) := by
  unfold readIn at h
  split_ifs at h with small
  replace h := Option.bind_eq_some_iff.1 h
  obtain ⟨⟨y, b⟩, h, e⟩ := h
  cases b with
  | true => cases e
  | false =>
    obtain rfl := Option.some.inj e
    have len : s.length = U.length + V.length + W.length := by rw [← List.length_reverse, hs]; simp [Nat.add_assoc]
    have one : ∀ i, i < V.length → s.reverse[U.length + i]? = (V[i]?).map (·.after K) := fun i hi => by
      rw [hs, List.append_assoc, List.getElem?_append_right (by omega), Nat.add_sub_cancel_left, List.getElem?_append_left (by simpa using hi), List.getElem?_map]
    unfold numbersOf at h ⊢
    rw [len, onesOf_shift small]
    rw [List.length_reverse] at h
    have below : ∀ i ∈ onesOf x V.length, i < V.length := fun i hi => by rw [onesOf_eq] at hi; exact List.mem_range.1 (List.mem_filter.1 hi).1
    simp only [List.reverse_reverse] at h
    revert below h
    generalize onesOf x V.length = is
    have go : ∀ (is : List ℕ) (z z' : List ℕ × Bool), (∀ i ∈ is, i < V.length) →
        is.foldlM (fun x i => match V[i]? with | some (Result.value b) => some (x.1, x.2 ^^ b) | some (Result.number j) => some (x.1 ++ [j], x.2) | _ => none) z = some z' →
        (is.map (U.length + ·)).foldlM (fun x i => match s.reverse[i]? with | some (Result.value b) => some (x.1, x.2 ^^ b) | some (Result.number j) => some (x.1 ++ [j], x.2) | _ => none)
          (z.1.map (K + ·), z.2) = some (z'.1.map (K + ·), z'.2) := by
      intro is
      induction is with
      | nil => intro z z' _ h; obtain rfl := Option.some.inj h; rfl
      | cons i is ih =>
        intro z z' below h
        rw [List.foldlM_cons] at h
        obtain ⟨z₁, h1, h2⟩ := Option.bind_eq_some_iff.1 h
        have := ih z₁ z' (fun j hj => below j (List.mem_cons_of_mem _ hj)) h2
        rw [List.map_cons, List.foldlM_cons, one i (below i List.mem_cons_self)]
        cases hv : V[i]? with
        | none => rw [hv] at h1; cases h1
        | some r => cases r with
          | hidden => rw [hv] at h1; cases h1
          | value b => rw [hv] at h1; obtain rfl := Option.some.inj h1; exact this
          | number j =>
            rw [hv] at h1; obtain rfl := Option.some.inj h1
            simp only [List.map_append, List.map_cons, List.map_nil] at this
            exact this
    intro below h
    exact go is ([], false) (y, false) below h
end LogicalQ
