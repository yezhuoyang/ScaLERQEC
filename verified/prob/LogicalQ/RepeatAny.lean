import LogicalQ.AfterCalls
/-!
# The mean number of rounds from a few calls

A program repeats a call at most `M + 1` times.  Whether it goes on depends on which results are the same, and two runs of equal results are independent if there is a comparison between them that nobody asks for.  So the kernel has to look
only at `k + 1` calls after each other, for the longest run of `k` comparisons, and not at all `M + 1`.  These calls can come after any others: errors before them change the checks only by a sign, and the kernel looks at all signs at once.

* `RepeatCalls.chance_parts`: the probability that some results are the same is a product over the runs.
* `RepeatCalls.mean_blocks`: so the mean is between two sums of such products.
* `Until.singles_right`: for a rule that waits for equal results, `M + 1 − (M − 1)·[s[0] = s[1]] − (M − 2)·[s[1] = s[2]] − …` is at most the counter, for every `M`.
-/
namespace LogicalQ
open Noise Noise.Spectrum Noise.Curves Noise.RoundMeans ScalerCore.Clifford

/-! ## Comparisons -/

theorem all_any {l : List (List ℕ)} {f g : List ℕ → Bool} (h : ∀ a ∈ l, f a = g a) : l.any f = l.any g := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.any_cons, List.any_cons, h a List.mem_cons_self, ih fun b hb => h b (List.mem_cons_of_mem _ hb)]
theorem range_sum (n : ℕ) (f : ℕ → ℝ) : ∑ k ∈ Finset.range n, f k = ((List.range n).map f).sum := by
  induction n with
  | zero => simp
  | succ n ih => rw [Finset.sum_range_succ, ih, List.range_succ, List.map_append, List.sum_append]; simp

theorem Until.same_about {z : ℕ} {reads : ℕ × List (List ℕ)} (own : (reads.2.all fun x => x.all (Nat.blt · reads.1)) = true) {i j : ℕ} (h : i ≤ j) : About (z + (j + 1) * reads.1) (same z reads i) := fun r r' h' => by
  have bit (k : ℕ) (hk : k ≤ j) (y : List ℕ) (hy : y ∈ reads.2) : xorOf (y.map (z + k * reads.1 + ·)) r = xorOf (y.map (z + k * reads.1 + ·)) r' := by
    rw [xorOf_map, xorOf_map]
    refine xorOf_same fun a ha => h' _ ?_
    have : a < reads.1 := Nat.blt_eq.mp (List.all_eq_true.1 (List.all_eq_true.1 own y hy) a ha)
    calc _ < z + (k * reads.1 + reads.1) := by omega
      _ = z + (k + 1) * reads.1 := by ring
      _ ≤ _ := Nat.add_le_add_left (Nat.mul_le_mul_right _ (by omega)) _
  unfold same AverageCalls.differ
  refine congrArg _ (all_any fun y hy => ?_)
  dsimp only
  rw [bit i h y hy]
  split_ifs with h0
  · rfl
  · simp only [Option.elim_some]; rw [bit (i - 1) (by omega) y hy]
theorem Until.again_about {u : Until} {z : ℕ} {reads : ℕ × List (List ℕ)} (own : (reads.2.all fun x => x.all (Nat.blt · reads.1)) = true) (j : ℕ) : About (z + (j + 1) * reads.1) (u.again z reads j) := fun r r' h => by
  unfold again
  rw [List.map_congr_left fun i hi => same_about own (Nat.lt_succ_iff.1 (List.mem_range.1 hi)) r r' h]

/-- Are the results of a call the same as those of the call before it, which has its first measurement at the place `q`? -/
def Until.equalAt (q : ℕ) (reads : ℕ × List (List ℕ)) (r : ℕ → Bool) : Bool := reads.2.all fun y => !(xorOf (y.map (q + reads.1 + ·) ++ y.map (q + ·)) r)
/-- The next `N` comparisons after this place -/
def Until.equals (N q : ℕ) (reads : ℕ × List (List ℕ)) (r : ℕ → Bool) : List Bool := (List.range N).map fun i => equalAt (q + i * reads.1) reads r
theorem Until.same_equalAt (z₀ : ℕ) (reads : ℕ × List (List ℕ)) (i : ℕ) (r : ℕ → Bool) : same z₀ reads (i + 1) r = equalAt (z₀ + i * reads.1) reads r := by
  rw [same, AverageCalls.differ, equalAt, Bool.eq_iff_iff, Bool.not_eq_true', List.any_eq_false, List.all_eq_true]
  refine forall₂_congr fun y _ => ?_
  rw [xorOf_append]
  simp only [Nat.add_one_ne_zero, if_false, Option.elim_some, Nat.add_sub_cancel, Bool.not_eq_true, Bool.not_eq_true', show z₀ + (i + 1) * reads.1 = z₀ + i * reads.1 + reads.1 by ring]
/-- `k` comparisons after each other as bits, after `z` signs -/
def Until.next (k z : ℕ) (reads : ℕ × List (List ℕ)) : Asked :=
  { bits := (List.range k).flatMap fun i => reads.2.map fun y => y.map (z + i * reads.1 + reads.1 + ·) ++ y.map (z + i * reads.1 + ·), parts := [], event := .unequal 0 }
theorem Until.quiet_word (A : Asked) (r : ℕ → Bool) : quiet A.bits.length (A.word r) = A.bits.all fun l => !(xorOf l r) := by
  have small : A.word r < 2 ^ A.bits.length := Nat.ofBits_lt_two_pow _
  rw [quiet, Nat.mod_eq_of_lt small, Bool.eq_iff_iff, Nat.beq_eq, List.all_eq_true]
  have bit (i : ℕ) (hi : i < A.bits.length) : (A.word r).testBit i = xorOf A.bits[i] r := by
    rw [Asked.word, Nat.testBit_ofBits, dif_pos hi]; simp
  constructor
  · intro h y hy
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hy
    rw [← bit i hi, h, Nat.zero_testBit]; rfl
  · intro h
    refine Nat.eq_of_testBit_eq fun i => ?_
    rw [Nat.zero_testBit]
    by_cases hi : i < A.bits.length
    · rw [bit i hi]; simpa using h _ (List.getElem_mem hi)
    · exact Nat.testBit_lt_two_pow (small.trans_le (Nat.pow_le_pow_right (by norm_num) (not_lt.1 hi)))
theorem Until.next_length (k z : ℕ) (reads : ℕ × List (List ℕ)) : (next k z reads).bits.length = reads.2.length * k := by simp [next, Nat.mul_comm]
theorem Until.next_word (k z : ℕ) (reads : ℕ × List (List ℕ)) (r : ℕ → Bool) : quiet (reads.2.length * k) ((next k z reads).word r) = (equals k z reads r).all id := by
  rw [← next_length k z reads, quiet_word, next, equals, List.all_flatMap, List.all_map]
  refine congrArg _ (funext fun i => ?_)
  simp only [List.all_map, Function.comp_def, equalAt, id]

theorem Until.equals_add (N N' q : ℕ) (reads : ℕ × List (List ℕ)) (r : ℕ → Bool) : equals (N + N') q reads r = equals N q reads r ++ equals N' (q + N * reads.1) reads r := by
  rw [equals, List.range_add, List.map_append, List.map_map]
  refine congrArg _ (List.map_congr_left fun i _ => ?_)
  simp only [Function.comp]; congr 1; ring
theorem Until.equals_length (N q : ℕ) (reads : ℕ × List (List ℕ)) (r : ℕ → Bool) : (equals N q reads r).length = N := by simp [equals]

theorem Noise.RoundMeans.allZero_append : ∀ {S z S' z' : List Bool}, S.length = z.length → allZero (S ++ S') (z ++ z') = (allZero S z && allZero S' z')
  | [], [], _, _, _ => by simp [allZero]
  | true :: S, b :: z, S', z', h => by simp only [List.cons_append, allZero, allZero_append (Nat.succ.inj h), Bool.and_assoc]
  | false :: S, _ :: z, S', z', h => by simp only [List.cons_append, allZero, allZero_append (Nat.succ.inj h)]
theorem Noise.RoundMeans.allZero_all : ∀ z : List Bool, allZero (List.replicate z.length true) z = z.all id
  | [] => rfl
  | b :: z => by rw [List.length_cons, List.replicate_succ, allZero, allZero_all z]; rfl

/-! ## The rule -/

/-- The counter for each word is between these sums. -/
structure Until.Between (u : Until) (M : ℕ) (few many : Parts) : Prop where
  long : ∀ a ∈ few ++ many, a.2.length = M
  count : ∀ z : List Bool, z.length = M → few.count z ≤ u.count [] z ∧ u.count [] z ≤ many.count z
/-- The same by the kernel, for all words -/
theorem Until.Between.of {u : Until} {M : ℕ} {few many : Parts} (within : u.within M few many = true) : u.Between M few many := by
  simp only [Until.within, Bool.and_eq_true, List.all_eq_true, Nat.beq_eq, decide_eq_true_eq] at within
  exact ⟨fun a ha => (List.mem_append.1 ha).elim (within.1.1 a) (within.1.2 a), fun z hz => within.2 z (hz ▸ mem_allWords z)⟩

/-- The rule ends the calls only after a comparison that says equal, and for `t > 1` only if the last `t` do.  With `first` this can be the comparison of the first result with 0. -/
def Until.needs (first : Bool) (t : ℕ) : Until → Bool
  | .equal n => Nat.blt 0 t && Nat.ble t n
  | .words zero l => Nat.beq t 1 && l.all fun w => (if zero && !first then w.tail else w).any (!·)
theorem Until.needs_right {first : Bool} {t : ℕ} {u : Until} (h : u.needs first t = true) {z : List Bool} (e : u.ends z = true) :
    ∃ i, i < z.length ∧ (first = false → 0 < i) ∧ (i + 1) % t = 0 ∧ z[i]? = Option.some true := by
  cases u with
  | equal n =>
    simp only [needs, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq] at h
    simp only [ends, Bool.and_eq_true, Nat.ble_eq, List.all_eq_true, id] at e
    obtain ⟨long, all⟩ := e
    -- the last multiple of `t`
    have parts := Nat.div_add_mod z.length t
    have small := Nat.mod_lt z.length h.1
    set j := t * (z.length / t) with hj
    have two : 2 ≤ j := by
      by_contra no
      have : 0 < z.length / t := Nat.div_pos (by omega) h.1
      have : t ≤ j := Nat.le_mul_of_pos_right _ this
      have t1 : t = 1 := by omega
      rw [t1, Nat.mod_one] at parts; omega
    refine ⟨j - 1, by omega, fun _ => by omega, ?_, ?_⟩
    · rw [show j - 1 + 1 = j by omega, hj, Nat.mul_mod_right]
    · rw [List.getElem?_eq_getElem (by omega)]
      refine congrArg Option.some (all _ ?_)
      rw [List.mem_iff_getElem?]
      exact ⟨j - 1 - (z.length - n), by rw [List.getElem?_drop, show z.length - n + (j - 1 - (z.length - n)) = j - 1 by omega, List.getElem?_eq_getElem (by omega)]⟩
  | words zero l =>
    simp only [needs, Bool.and_eq_true, Nat.beq_eq, List.all_eq_true] at h
    obtain ⟨rfl, h⟩ := h
    simp only [ends, List.contains_iff_mem] at e
    have one := h _ e
    have : (z.map not).any (!·) = true ∧ (first = false → (z.tail.map not).any (!·) = true) := by
      have tail (h : (z.tail.map not).any (!·) = true) : (z.map not).any (!·) = true := by
        obtain ⟨b, hb, nb⟩ := List.any_eq_true.1 h
        obtain ⟨c, hc, rfl⟩ := List.mem_map.1 hb
        exact List.any_eq_true.2 ⟨_, List.mem_map.2 ⟨c, List.mem_of_mem_tail hc, rfl⟩, nb⟩
      cases zero <;> cases first <;> simp only [Bool.not_true, Bool.not_false, and_true, and_false, if_true, Bool.false_eq_true, if_false, List.map_tail] at one tail ⊢
      · exact ⟨tail one, fun _ => one⟩
      · exact ⟨tail one, fun h => by simp at h⟩
      · exact ⟨tail one, fun _ => one⟩
      · exact ⟨one, fun h => by simp at h⟩
    have found {l : List Bool} (h : (l.map not).any (!·) = true) : ∃ i, i < l.length ∧ l[i]? = Option.some true := by
      obtain ⟨b, hb, nb⟩ := List.any_eq_true.1 h
      obtain ⟨c, hc, rfl⟩ := List.mem_map.1 hb
      obtain ⟨i, hi, e⟩ := List.getElem_of_mem hc
      exact ⟨i, hi, by rw [List.getElem?_eq_getElem hi, e]; simpa using nb⟩
    cases first with
    | true =>
      obtain ⟨i, hi, e⟩ := found this.1
      exact ⟨i, hi, fun h => by simp at h, Nat.mod_one _, e⟩
    | false =>
      obtain ⟨i, hi, e⟩ := found (this.2 rfl)
      rw [List.length_tail] at hi
      exact ⟨i + 1, by omega, fun _ => i.succ_pos, Nat.mod_one _, by rw [← List.getElem?_tail]; exact e⟩
/-- If the calls end before the limit, the rule holds there. -/
theorem Until.count_ends (u : Until) : ∀ done z : List Bool, u.count done z ≤ z.length → u.ends (done ++ z.take (u.count done z)) = true
  | _, [], h => by simp [count] at h
  | done, b :: z, h => by
    rw [count] at h ⊢
    split_ifs at h ⊢ with e
    · simpa using e
    · have := Until.count_ends u (done ++ [b]) z (by simpa using h)
      rwa [List.append_assoc, List.singleton_append] at this

/-- Only the comparison number `j` -/
def single (M j : ℕ) : List Bool := (List.replicate M false).set j true
theorem allZero_none : ∀ z : List Bool, allZero (List.replicate z.length false) z = true
  | [] => rfl
  | _ :: z => by rw [List.length_cons, List.replicate_succ, allZero]; exact allZero_none z
theorem allZero_single : ∀ (z : List Bool) (j : ℕ) (hj : j < z.length), allZero (single z.length j) z = z[j]
  | b :: z, 0, _ => by simp [single, List.replicate_succ, allZero, allZero_none]
  | b :: z, j + 1, h => by
    have := allZero_single z j (by simpa using h)
    simpa [single, List.replicate_succ, allZero] using this
/-- `M + 1 − (M − 1)·[s[0] = s[1]] − (M − 2)·[s[1] = s[2]] − …`, for `t > 1` only with the comparisons number t, 2·t, …, and with `first` also `− M·[s[0] = 0]` -/
def singles (first : Bool) (t M : ℕ) : Parts := ((M + 1 : ℕ), List.replicate M false) :: ((List.range M).filter fun i => (i + 1) % t = 0 ∧ (first = false → 0 < i)).map fun i => (-((M - i : ℕ) : ℤ), single M i)
/-- **A rule that waits for equal results** ends the calls early only if there are two of them. -/
theorem Until.singles_right {first : Bool} {t : ℕ} {u : Until} (h : u.needs first t = true) (M : ℕ) : u.Between M (singles first t M) [((M + 1 : ℕ), List.replicate M false)] := by
  constructor
  · intro a ha
    rcases List.mem_append.1 ha with ha | ha
    · rcases List.mem_cons.1 ha with rfl | ha
      · simp
      · obtain ⟨i, -, rfl⟩ := List.mem_map.1 ha
        simp [single]
    · obtain rfl := List.mem_singleton.1 ha
      simp
  · intro z hz
    have most := (u.count_between [] z).2
    rw [hz] at most
    have all : allZero (List.replicate M false) z = true := by rw [← hz]; exact allZero_none z
    constructor
    · rw [Parts.count, singles, List.map_cons, List.sum_cons, List.map_map]
      dsimp only
      rw [all, if_pos rfl, mul_one]
      set l := ((List.range M).filter fun i => (i + 1) % t = 0 ∧ (first = false → 0 < i)).map ((fun a : ℤ × List Bool => a.1 * if allZero a.2 z then 1 else 0) ∘ fun i => (-((M - i : ℕ) : ℤ), single M i)) with hl
      have below : ∀ y ∈ l, y ≤ 0 := fun y hy => by
        obtain ⟨i, -, rfl⟩ := List.mem_map.1 hy
        simp only [Function.comp]
        split_ifs <;> simp
      by_cases early : u.count [] z ≤ z.length
      · obtain ⟨i, hi, later, period, e⟩ := Until.needs_right h (Until.count_ends u [] z early)
        rw [List.nil_append] at hi e
        rw [List.length_take, Nat.min_eq_left early] at hi
        rw [List.getElem?_take_of_lt hi] at e
        obtain ⟨hz', e⟩ := List.getElem?_eq_some_iff.1 e
        have mem : (-((M - i : ℕ) : ℤ)) * (if allZero (single M i) z then 1 else 0) ∈ l :=
          List.mem_map.2 ⟨i, List.mem_filter.2 ⟨List.mem_range.2 (by omega), decide_eq_true ⟨period, later⟩⟩, rfl⟩
        have := below_one below mem
        rw [show allZero (single M i) z = true from by rw [← hz, allZero_single z i hz', e], if_pos rfl] at this
        omega
      · have := sum_le_zero below
        omega
    · rw [Parts.count, List.map_singleton, List.sum_singleton]
      dsimp only
      rw [all, if_pos rfl]
      omega
where
  sum_le_zero : ∀ {l : List ℤ}, (∀ y ∈ l, y ≤ 0) → l.sum ≤ 0
    | [], _ => le_rfl
    | b :: l, h => by
      rw [List.sum_cons]
      have := h b List.mem_cons_self
      have := sum_le_zero fun y hy => h y (List.mem_cons_of_mem b hy)
      omega
  below_one {l : List ℤ} {a : ℤ} (h : ∀ y ∈ l, y ≤ 0) (ha : a ∈ l) : l.sum ≤ a := by
    induction l with
    | nil => cases ha
    | cons b l ih =>
      rw [List.sum_cons]
      have b0 := h b List.mem_cons_self
      have rest := fun y hy => h y (List.mem_cons_of_mem _ hy)
      rcases List.mem_cons.1 ha with rfl | ha
      · have := sum_le_zero rest; omega
      · have := ih rest ha; omega

namespace RepeatCalls
variable {m : ℕ} {e : RepeatCalls m} {turn : Straight} {start : SignSums} {reads : ℕ × List (List ℕ)} {R : Shares} {x : String} {L c α β M : ℕ} {V : Values}

/-- **What the kernel finds about one call**: all operations are possible, it has so many results, and it changes each of the checks at most by a sign. -/
structure OneCall (e : RepeatCalls m) (turn : Straight) (start : SignSums) (reads : ℕ × List (List ℕ)) : Prop where
  possible : ((allOps turn.does).all fun op => decide (op.isFault = false ∧ op.physical m) && Blind op) = true
  measures : (after (allOps turn.does) {}).recs = reads.1
  own : (reads.2.all fun x => x.all (Nat.blt · reads.1)) = true
  one : turn.adds = 1
  known : 0 < start.length
  keeps : keepsSigns m (start.map (·.1)) (allOps turn.does) = true

/-- **What it finds about `k + 1` calls**: their noise is that of the model.  Whatever the signs of the checks are, without noise all results are the same, and the errors flip in the comparisons what `R` says. -/
structure Block (e : RepeatCalls m) (turn : Straight) (start : SignSums) (reads : ℕ × List (List ℕ)) (R : Shares) (x : String) (L c α β k : ℕ) : Prop where
  noise : e.call.noise.fits e.call.data (List.range m) (turn.times k).tick.circuit = true
  still : (Until.next k start.length reads).walk (signsOf (start.map (·.1))) (turn.times k).tick.does [] = true
  errors : ((Until.next k start.length reads).quick m ((signsOf (start.map (·.1))).at start.length []) (turn.times k).tick.given (turn.times k).tick.circuit []).elim false (fun T =>
    (sharesOf T (reads.2.length * k) [(x, 1, 1, 1)] L c α β).elim false fun W => decide (W = runTable reads.2.length R (false, k))) = true

/-- The checks are 1 or −1, and there are no later results. -/
structure Ready (m : ℕ) (start : SignSums) (p : Pos) (b : Branch) : Prop where
  after : 0 < p.recs
  zero : ∀ j, p.recs ≤ j → b.recs j = false
  norm : norm m b.state ≠ 0
  signed : ∀ Q ∈ start.map (·.1), Signed Q b.state

theorem OneCall.right (C : e.OneCall turn start reads) : turn.Right m := fun op hop => of_decide_eq_true (Bool.and_eq_true_iff.1 (List.all_eq_true.1 C.possible op hop)).1
theorem OneCall.ops (C : e.OneCall turn start reads) : ∀ k, (∀ op ∈ allOps (turn.times k).does, Blind op = true) ∧ Steady m (start.map (·.1)) (allOps (turn.times k).does)
  | 0 => ⟨fun op hop => (Bool.and_eq_true_iff.1 (List.all_eq_true.1 C.possible op hop)).2, .of C.keeps⟩
  | k + 1 => by
    obtain ⟨h, h'⟩ := C.ops 0
    obtain ⟨ih, ih'⟩ := C.ops k
    rw [Straight.times, Straight.then_ops]
    exact ⟨fun op hop => (List.mem_append.1 hop).elim (h op) (ih op), h'.append ih'⟩
theorem OneCall.recs (C : e.OneCall turn start reads) (p : Pos) : ∀ k, (after (allOps (turn.times k).does) p).recs = p.recs + (k + 1) * reads.1
  | 0 => by rw [Straight.times, after_recs_add, C.measures]; ring
  | k + 1 => by
    have h := C.recs p k
    rw [after_recs_add] at h
    rw [Straight.times, Straight.then_ops, after_append, after_recs_add, after_recs_add, C.measures, add_right_comm, h]; ring

/-- **A run of equal results**, after any calls with errors -/
theorem chance_block {k : ℕ} (C : e.OneCall turn start reads) (B : e.Block turn start reads R x L c α β k) (fits : e.call.data.Fits V) (value : (e.call.noise.values V).number x = V.number x)
    (inside : 0 ≤ V.number x ∧ V.number x ≤ α / β) {p : Pos} {b : Branch} (ready : Ready m start p b) :
    e.call.noise.after V (List.range m) m (turn.times k).tick p b (fun b' => if (Until.equals k p.recs reads b'.recs).all id then 1 else 0) = P reads.2.length R (V.number x / L) (false, k) := by
  have width : (Until.next k start.length reads).bits.length + (Until.next k start.length reads).parts.length = reads.2.length * k := Until.next_length ..
  obtain ⟨signs, hψ⟩ := signed_start ready.norm ready.signed
  rw [List.length_map] at hψ
  have size : ((signsOf (start.map (·.1))).at start.length signs).length = start.length := by simp [SignSums.at, signsOf_length]
  have same := B.errors
  generalize found : (Until.next k start.length reads).quick m ((signsOf (start.map (·.1))).at start.length []) (turn.times k).tick.given (turn.times k).tick.circuit [] = T at same
  cases T with
  | none => simp at same
  | some T =>
  rw [Option.elim_some, ← width] at same
  generalize shares : sharesOf T ((Until.next k start.length reads).bits.length + (Until.next k start.length reads).parts.length) [(x, 1, 1, 1)] L c α β = W at same
  cases W with
  | none => simp at same
  | some W =>
  obtain rfl : W = _ := of_decide_eq_true same
  have table := Asked.quick_right found
  rw [Asked.table_signs _ _ _ _ [] signs] at table
  have terms : Terms.Right [(x, 1, 1, 1)] (e.call.noise.values V) (V.number x) := by simpa [Terms.Right] using value
  obtain ⟨-, small, low, fine, rows⟩ := sharesOf_rows shares terms inside.1 inside.2
  set φ : ℕ → ℕ → Bool := fun d _ => quiet (reads.2.length * k) d with hφ
  obtain ⟨c', hc', -, told⟩ := Model.ends_told (Model.fits_right B.noise) table (fun c' hc => by
      obtain rfl := Option.some.inj ((turn.times k).tick.is.symm.trans hc)
      exact Asked.known_right table hc (Asked.known_of B.still)) small φ fits fine (s := .eq) (q := likely (fun v => (Until.next k start.length reads).reads φ v) (V.number x / L) (runTable reads.2.length R (false, k)) 0) (by
    rw [likely_eq low]
    refine ((prob_flips (N := (Until.next k start.length reads).bits.length + (Until.next k start.length reads).parts.length) (fun l hl a ha => ?_) ((Until.next k start.length reads).reads φ)).trans ?_).symm
    · obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hl
      obtain ⟨b, hb, rfl⟩ := List.mem_map.1 ha
      exact low r hr b hb
    · rw [rows])
  obtain rfl := Option.some.inj ((turn.times k).tick.is.symm.trans hc')
  have chance := told b.state hψ []
  rw [← Deciding.chance_ends (by simp) _ [], show (Until.next k start.length reads).tells φ = fun r _ => (Until.equals k start.length reads r).all id = true from by
    funext r v; exact congrArg (· = true) (Until.next_word k start.length reads r)] at chance
  have like : Like p.recs start.length b (((signsOf (start.map (·.1))).at start.length signs).branch b.state) := ⟨rfl, fun j => by
    rw [ready.zero _ (Nat.le_add_right _ _)]
    simp [Start.branch, record, size]⟩
  have moved := Model.after_like (M := e.call.noise) (V := V) (resting := List.range m) (n := m) (a := (turn.times k).tick) (by rw [Straight.tick_ops]; exact (C.ops k).1) (d := p.dets) (d' := 0) ready.after C.known like
    (f := fun b' => if (Until.equals k p.recs reads b'.recs).all id then 1 else 0) (f' := fun b' => if (Until.equals k start.length reads b'.recs).all id then 1 else 0) fun b b' h => by
      have : Until.equals k p.recs reads b.recs = Until.equals k start.length reads b'.recs := by
        unfold Until.equals Until.equalAt
        simp only [xorOf_append, xorOf_map, Nat.add_assoc, h.recs]
      exact congrArg (fun z : List Bool => if z.all id then (1 : ℝ) else 0) this
  refine moved.trans (Eq.trans ?_ (chance.trans ?_))
  · refine (Eq.trans ?_ (Model.after_congr (C.right.times k).tick fun b' h0 _ => holdsIn_results (φ := fun r => (Until.equals k start.length reads r).all id = true) h0).symm)
    rw [size]
  · rw [P_table]
    refine congrArg (fun g => likely g _ _ 0) (funext fun v => ?_)
    simp only [Asked.reads, hφ, Until.next_length, quiet, Nat.mod_mod]

/-- **The probability that some results are the same**, after any calls: a product over the runs.  `S` says which comparisons are asked for. -/
theorem chance_parts (C : e.OneCall turn start reads) (fits : e.call.data.Fits V) (value : (e.call.noise.values V).number x = V.number x) (inside : 0 ≤ V.number x ∧ V.number x ≤ α / β) :
    ∀ (S : List Bool) (l : ℕ), (∀ k ∈ runs false l S, e.Block turn start reads R x L c α β k.2) → ∀ {p : Pos} {b : Branch}, Ready m start p b →
    e.call.noise.after V (List.range m) m (turn.times (l + S.length)).tick p b (fun b' => if allZero (List.replicate l true ++ S) (Until.equals (l + S.length) p.recs reads b'.recs) then 1 else 0) =
      ((runs false l S).map (P reads.2.length R (V.number x / L))).prod
  | [], l, B, p, b, ready => by
    have all (r : ℕ → Bool) : allZero (List.replicate l true ++ []) (Until.equals (l + 0) p.recs reads r) = (Until.equals l p.recs reads r).all id := by
      rw [List.append_nil, Nat.add_zero, ← allZero_all, Until.equals_length]
    simp only [List.length_nil, all]
    rw [Nat.add_zero, runs] at *
    split_ifs at B ⊢ with h
    · subst h; exact Model.after_const (C.right.times 0).tick ready.norm _
    · rw [chance_block C (B _ (List.mem_singleton.2 rfl)) fits value inside ready]; simp
  | true :: S, l, B, p, b, ready => by
    have ih := chance_parts C fits value inside S (l + 1) B ready
    rw [List.replicate_succ', List.append_assoc, List.singleton_append, show l + 1 + S.length = l + (true :: S).length by rw [List.length_cons]; ring] at ih
    exact ih
  | false :: S, l, B, p, b, ready => by
    have next := C.recs p l
    have split (r : ℕ → Bool) : allZero (List.replicate l true ++ false :: S) (Until.equals (l + (false :: S).length) p.recs reads r) =
        ((Until.equals l p.recs reads r).all id && allZero S (Until.equals S.length (p.recs + (l + 1) * reads.1) reads r)) := by
      rw [Until.equals_add, allZero_append (by simp [Until.equals_length]), List.length_cons, Nat.add_comm S.length 1, Until.equals_add 1, show Until.equals 1 (p.recs + l * reads.1) reads r = [_] from rfl, List.singleton_append,
        allZero, Nat.one_mul, show p.recs + l * reads.1 + reads.1 = p.recs + (l + 1) * reads.1 by ring, ← allZero_all, Until.equals_length]
    have B' : ∀ k ∈ runs false 0 S, e.Block turn start reads R x L c α β k.2 := fun k hk => B k (by rw [runs]; split_ifs <;> simp [hk])
    set q := ((runs false 0 S).map (P reads.2.length R (V.number x / L))).prod with hq
    simp only [split]
    rw [List.length_cons, ← Nat.add_assoc, Straight.times_add, Straight.then_tick, Model.after_then (C.right.times l) (C.right.times S.length).tick (B := 1) fun b => by split_ifs <;> simp]
    -- the rest does not depend on what was before it
    refine (Model.after_signed (C.right.times l).tick (K := start.map (·.1)) (by rw [Straight.tick_ops]; exact (C.ops l).2) ready.after ready.zero ready.signed
      (g := fun b' => q * if (Until.equals l p.recs reads b'.recs).all id then 1 else 0) fun b' h0 zero' signed' => ?_).trans ?_
    · rw [Straight.tick_ops, next] at zero'
      have ready' : Ready m start (after (allOps (turn.times l).does) p) b' := ⟨by rw [next]; have := ready.after; omega, by rw [next]; exact zero', h0, signed'⟩
      have ih := chance_parts C fits value inside S 0 B' ready'
      simp only [List.replicate_zero, List.nil_append, Nat.zero_add, next] at ih
      rw [← hq] at ih
      have before (b'' : Branch) (old : ∀ j < (after (allOps (turn.times l).does) p).recs, b''.recs j = b'.recs j) : Until.equals l p.recs reads b''.recs = Until.equals l p.recs reads b'.recs :=
        List.map_congr_left fun i hi => by
          unfold Until.equalAt
          refine all_all fun y hy => ?_
          have own := List.all_eq_true.1 (List.all_eq_true.1 C.own y hy)
          have hi := List.mem_range.1 hi
          have le : (i + 2) * reads.1 ≤ (l + 1) * reads.1 := Nat.mul_le_mul_right _ (by omega)
          have e : (i + 2) * reads.1 = i * reads.1 + reads.1 + reads.1 := by ring
          rw [xorOf_append, xorOf_append, xorOf_map, xorOf_map, xorOf_map, xorOf_map]
          rw [next] at old
          congr 2
          · exact xorOf_same fun a ha => old _ (by have := Nat.blt_eq.mp (own a ha); omega)
          · exact xorOf_same fun a ha => old _ (by have := Nat.blt_eq.mp (own a ha); omega)
      rw [Model.after_congr (C.right.times S.length).tick (g := fun b'' => (if (Until.equals l p.recs reads b'.recs).all id then 1 else 0) *
        if allZero S (Until.equals S.length (p.recs + (l + 1) * reads.1) reads b''.recs) then 1 else 0) fun b'' _ old => by
          rw [before b'' old]; cases (Until.equals l p.recs reads b'.recs).all id <;> simp, Model.after_mul, ih, mul_comm]
    · rw [Model.after_mul, runs]
      split_ifs with h
      · subst h
        rw [show (fun b' : Branch => if (Until.equals 0 p.recs reads b'.recs).all id then (1 : ℝ) else 0) = fun _ => 1 from rfl, Model.after_const (C.right.times 0).tick ready.norm, mul_one, hq]
      · have b0 : (false, l) ∈ runs false l (false :: S) := by rw [runs, if_neg h]; exact List.mem_cons_self
        rw [chance_block C (B _ b0) fits value inside ready, List.map_cons, List.prod_cons, mul_comm, hq]
where
  all_all {l : List (List ℕ)} {f g : List ℕ → Bool} (h : ∀ a ∈ l, f a = g a) : l.all f = l.all g := by
    induction l with
    | nil => rfl
    | cons a l ih => rw [List.all_cons, List.all_cons, h a List.mem_cons_self, ih fun b hb => h b (List.mem_cons_of_mem _ hb)]

/-! ### From the beginning -/

theorem _root_.LogicalQ.Until.same_split (z : ℕ) (reads : ℕ × List (List ℕ)) (r : ℕ → Bool) (k n : ℕ) :
    (List.range (k + (n + 1))).map (Until.same z reads · r) = (List.range k).map (Until.same z reads · r) ++ Until.same z reads k r :: Until.equals n (z + k * reads.1) reads r := by
  rw [List.range_add, List.map_append, List.map_map, List.range_succ_eq_map, List.map_cons, List.map_map]
  refine congrArg _ (congrArg _ (List.map_congr_left fun i _ => ?_))
  simp only [Function.comp, Nat.succ_eq_add_one, ← Nat.add_assoc, Until.same_equalAt]
  congr 1; ring
theorem Ready.first (C : e.OneCall turn start reads) {ψ : ScalerCore.Clifford.State} (hψ : (start.at 0 []).Of m ψ) : Ready m start { recs := (start.at 0 []).length } ((start.at 0 []).branch ψ) := by
  have z0 : 0 < (start.at 0 []).length := by simpa [SignSums.at] using C.known
  refine ⟨z0, fun j hj => ?_, hψ.1, fun Q hQ => ?_⟩
  · have hj : (start.at 0 []).length ≤ j := hj
    simp [Start.branch, record, hj]
  · obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hQ
    exact ⟨y.2.at 0 [], hψ.2 (y.1, y.2.at 0 []) (List.mem_map.2 ⟨y, hy, rfl⟩)⟩
/-- The first results are all 0. -/
theorem chance_first {k : ℕ} (C : e.OneCall turn start reads) (first : e.flows turn start reads R x L c α β (k + 1) = true) (fits : e.call.data.Fits V) (value : (e.call.noise.values V).number x = V.number x)
    (inside : 0 ≤ V.number x ∧ V.number x ≤ α / β) {ψ : ScalerCore.Clifford.State} (hψ : (start.at 0 []).Of m ψ) :
    e.call.noise.after V (List.range m) m (turn.times k).tick { recs := (start.at 0 []).length } ((start.at 0 []).branch ψ)
      (fun b => if allZero (List.replicate (k + 1) true) ((List.range (k + 1)).map (Until.same (start.at 0 []).length reads · b.recs)) then 1 else 0) = P reads.2.length R (V.number x / L) (true, k + 1) := by
  have h := chance_rounds first fits value inside hψ (allZero (List.replicate (k + 1) true))
  rw [Nat.add_sub_cancel] at h
  refine Eq.trans (Eq.symm ?_) (h.trans ?_)
  · exact Model.after_congr (C.right.times k).tick fun b' h0 _ =>
      holdsIn_results (φ := fun r => allZero (List.replicate (k + 1) true) ((List.range (k + 1)).map (Until.same (start.at 0 []).length reads · r)) = true) h0
  · rw [P, if_pos rfl, RoundMeans.V, List.length_replicate]
/-- The first results are all 0, and then there are runs of equal ones. -/
theorem chance_from {k : ℕ} (C : e.OneCall turn start reads) (first : e.flows turn start reads R x L c α β (k + 1) = true) (fits : e.call.data.Fits V) (value : (e.call.noise.values V).number x = V.number x)
    (inside : 0 ≤ V.number x ∧ V.number x ≤ α / β) {S : List Bool} (B : ∀ k ∈ runs false 0 S, e.Block turn start reads R x L c α β k.2) {ψ : ScalerCore.Clifford.State} (hψ : (start.at 0 []).Of m ψ) :
    e.call.noise.after V (List.range m) m (turn.times (k + S.length + 1)).tick { recs := (start.at 0 []).length } ((start.at 0 []).branch ψ)
      (fun b => if allZero (List.replicate (k + 1) true ++ false :: S) ((List.range (k + 1 + (S.length + 1))).map (Until.same (start.at 0 []).length reads · b.recs)) then 1 else 0) =
      P reads.2.length R (V.number x / L) (true, k + 1) * ((runs false 0 S).map (P reads.2.length R (V.number x / L))).prod := by
  have ready := Ready.first C hψ
  have begun := chance_first C first fits value inside hψ
  set z₀ := (start.at 0 []).length
  have next := C.recs { recs := z₀ } k
  dsimp only at next
  set q := ((runs false 0 S).map (P reads.2.length R (V.number x / L))).prod with hq
  have split (r : ℕ → Bool) : allZero (List.replicate (k + 1) true ++ false :: S) ((List.range (k + 1 + (S.length + 1))).map (Until.same z₀ reads · r)) =
      (allZero (List.replicate (k + 1) true) ((List.range (k + 1)).map (Until.same z₀ reads · r)) && allZero S (Until.equals S.length (z₀ + (k + 1) * reads.1) reads r)) := by
    rw [Until.same_split, allZero_append (by simp), allZero]
  simp only [split]
  rw [Straight.times_add, Straight.then_tick, Model.after_then (C.right.times k) (C.right.times S.length).tick (B := 1) fun b => by split_ifs <;> simp]
  refine (Model.after_signed (C.right.times k).tick (K := start.map (·.1)) (by rw [Straight.tick_ops]; exact (C.ops k).2) ready.after ready.zero ready.signed
    (g := fun b' => q * if allZero (List.replicate (k + 1) true) ((List.range (k + 1)).map (Until.same z₀ reads · b'.recs)) then 1 else 0) fun b' h0 zero' signed' => ?_).trans ?_
  · rw [Straight.tick_ops, next] at zero'
    have ready' : Ready m start (after (allOps (turn.times k).does) { recs := z₀ }) b' := ⟨by rw [next]; have : 0 < z₀ := ready.after; omega, by rw [next]; exact zero', h0, signed'⟩
    have rest := chance_parts C fits value inside S 0 B ready'
    simp only [List.replicate_zero, List.nil_append, Nat.zero_add, next] at rest
    rw [← hq] at rest
    have before (b'' : Branch) (old : ∀ j < (after (allOps (turn.times k).does) { recs := z₀ }).recs, b''.recs j = b'.recs j) :
        (List.range (k + 1)).map (Until.same z₀ reads · b''.recs) = (List.range (k + 1)).map (Until.same z₀ reads · b'.recs) :=
      List.map_congr_left fun i hi => Until.same_about C.own (Nat.lt_succ_iff.1 (List.mem_range.1 hi)) _ _ fun j hj => old j (by rw [next]; exact hj)
    rw [Model.after_congr (C.right.times S.length).tick (g := fun b'' => (if allZero (List.replicate (k + 1) true) ((List.range (k + 1)).map (Until.same z₀ reads · b'.recs)) then 1 else 0) *
      if allZero S (Until.equals S.length (z₀ + (k + 1) * reads.1) reads b''.recs) then 1 else 0) fun b'' _ old => by
        rw [before b'' old]; cases allZero (List.replicate (k + 1) true) ((List.range (k + 1)).map (Until.same z₀ reads · b'.recs)) <;> simp, Model.after_mul, rest, mul_comm]
  · rw [Model.after_mul, begun, mul_comm]

theorem runs_later : ∀ {S : List Bool} {l : ℕ} {k : Bool × ℕ}, k ∈ runs false l S → k.1 = false
  | [], l, k, h => by rw [runs] at h; split_ifs at h <;> simp at h; rw [h]
  | true :: S, l, k, h => runs_later (S := S) h
  | false :: S, l, k, h => by
    rw [runs] at h
    split_ifs at h
    · exact runs_later h
    · rcases List.mem_cons.1 h with rfl | h
      · rfl
      · exact runs_later h
theorem runs_trues (b : Bool) (S : List Bool) : ∀ k l, runs b l (List.replicate k true ++ S) = runs b (l + k) S
  | 0, _ => rfl
  | k + 1, l => by rw [List.replicate_succ, List.cons_append, runs, runs_trues b S k, Nat.add_right_comm, Nat.add_assoc]
theorem trues : ∀ S : List Bool, ∃ k, S = List.replicate k true ∨ ∃ S', S = List.replicate k true ++ false :: S'
  | [] => ⟨0, .inl rfl⟩
  | false :: S => ⟨0, .inr ⟨S, rfl⟩⟩
  | true :: S => by
    obtain ⟨k, h | ⟨S', h⟩⟩ := trues S
    · exact ⟨k + 1, .inl (by rw [h, List.replicate_succ])⟩
    · exact ⟨k + 1, .inr ⟨S', by rw [h, List.replicate_succ, List.cons_append]⟩⟩

/-- **What the kernel finds about a run**: `k` calls from the beginning, or `k + 1` calls after any others -/
def Known (e : RepeatCalls m) (turn : Straight) (start : SignSums) (reads : ℕ × List (List ℕ)) (R : Shares) (x : String) (L c α β : ℕ) (k : Bool × ℕ) : Prop :=
  if k.1 then e.flows turn start reads R x L c α β k.2 = true else e.Block turn start reads R x L c α β k.2

/-- **The mean number of rounds is between two sums of products.** -/
theorem mean_blocks (C : e.OneCall turn start reads) (limit : e.most = M + 1) (hM : 0 < M) {few many : Parts} (between : e.rule.Between M few many)
    (B : ∀ a ∈ few ++ many, ∀ k ∈ RoundMeans.runs true 0 a.2, e.Known turn start reads R x L c α β k) (fits : e.call.data.Fits V) (value : (e.call.noise.values V).number x = V.number x)
    (inside : 0 ≤ V.number x ∧ V.number x ≤ α / β) {ψ : ScalerCore.Clifford.State} (hψ : (start.at 0 []).Of m ψ) :
    few.runs.value (P reads.2.length R (V.number x / L)) ≤ (e.loop turn (start.at 0 []).length reads).rounds ⟨e.call.noise, List.range m, m, start.at 0 []⟩ V ψ ∧
      (e.loop turn (start.at 0 []).length reads).rounds ⟨e.call.noise, List.range m, m, start.at 0 []⟩ V ψ ≤ many.runs.value (P reads.2.length R (V.number x / L)) := by
  set z₀ := (start.at 0 []).length with hz₀
  have ready := Ready.first C hψ
  -- all calls that there can be before the last decision, without a decision
  set after' : (Branch → ℝ) → ℝ := fun f => e.call.noise.after V (List.range m) m (turn.times (M - 1)).tick { recs := z₀ } ((start.at 0 []).branch ψ) f with hafter
  let word (b : Branch) : List Bool := (List.range M).map (Until.same z₀ reads · b.recs)
  have long (b : Branch) : (word b).length = M := by simp [word]
  have mean : (e.loop turn z₀ reads).rounds ⟨e.call.noise, List.range m, m, start.at 0 []⟩ V ψ = after' fun b => (e.rule.count [] (word b) : ℝ) := by
    have fine := Deciding.turns_fine C.right C.measures (Until.again_about (z := z₀) (u := e.rule) C.own) M 0 (p := { recs := z₀ }) (by simp)
    have ends := H_split (S := ⟨e.call.noise, List.range m, m, start.at 0 []⟩) (L := e.loop turn z₀ reads) (V := V) C.one (by
      show (Deciding.turns _ _ 0 (e.most - 1)).Right m _
      rw [limit, Nat.add_sub_cancel]; exact fine) ψ hψ
    rw [ends, show (e.loop turn z₀ reads).most - 1 = M by show e.most - 1 = M; omega]
    have each (k : ℕ) (hk : k < M) : (e.loop turn z₀ reads).still ⟨e.call.noise, List.range m, m, start.at 0 []⟩ V ψ k = after' fun b => if k + 1 < e.rule.count [] (word b) then 1 else 0 := by
      show (Deciding.ends (turn.times k).tick).chance e.call.noise V (List.range m) m (start.at 0 []) ψ [] (fun r _ => Deciding.still (e.rule.again z₀ reads) 0 k r = true) = _
      rw [← Deciding.chance_longer C.right (show k ≤ M - 1 by omega) (Deciding.still_about fine hk)]
      refine (Model.after_congr (C.right.times _).tick fun b' h0 _ => holdsIn_results (φ := fun r => Deciding.still (e.rule.again z₀ reads) 0 k r = true) h0).trans ?_
      refine congrArg after' (funext fun b => if_congr ?_ rfl rfl)
      dsimp only
      rw [← Deciding.turnsOf_still (left := M) _ _ hk, Until.count_turns, ← List.range_eq_range']
      rfl
    rw [Finset.sum_congr rfl fun k hk => each k (Finset.mem_range.1 hk)]
    have all : (fun b => (e.rule.count [] (word b) : ℝ)) = fun b => ((List.range (M + 1)).map fun k => (1 : ℝ) * if decide (k < e.rule.count [] (word b)) then 1 else 0).sum := by
      funext b; rw [Until.count_sum, long]; simp only [decide_eq_true_eq]
    rw [all, hafter]
    dsimp only
    rw [(Model.after_events (fun k b => decide (k < e.rule.count [] (word b))) (fun _ => (1 : ℝ)) _).2, List.range_succ_eq_map, List.map_cons, List.sum_cons, List.map_map, one_mul]
    congr 1
    · have : (fun b : Branch => if decide (0 < e.rule.count [] (word b)) then (1 : ℝ) else 0) = fun _ => 1 := funext fun b => if_pos (decide_eq_true (Until.count_between _ _ _).1)
      rw [this, Model.after_const (C.right.times _).tick hψ.1]
    · rw [range_sum]
      refine congrArg List.sum (List.map_congr_left fun k _ => ?_)
      simp only [Function.comp, one_mul, decide_eq_true_eq]
  -- each sum has the mean that its products say
  have sums (c' : Parts) (known : ∀ a ∈ c', a ∈ few ++ many) : (∃ B', ∀ b, |(c'.count (word b) : ℝ)| ≤ B') ∧ (after' fun b => (c'.count (word b) : ℝ)) = c'.runs.value (P reads.2.length R (V.number x / L)) := by
    have events := Model.after_events (M := e.call.noise) (V := V) (resting := List.range m) (n := m) (a := (turn.times (M - 1)).tick) (p := { recs := z₀ }) (b := (start.at 0 []).branch ψ)
      (fun (a : ℤ × List Bool) b => allZero a.2 (word b)) (fun a => (a.1 : ℝ)) c'
    simp only [← Parts.count_cast] at events
    refine ⟨events.1, events.2.trans ?_⟩
    unfold Parts.runs Runs.value
    rw [List.map_map]
    refine congrArg List.sum (List.map_congr_left fun a ha => ?_)
    simp only [Function.comp]
    congr 1
    have size := between.long a (known a ha)
    have blocks := B a (known a ha)
    obtain ⟨_, Z⟩ := a
    dsimp only at size blocks ⊢
    obtain ⟨k, rfl | ⟨S, rfl⟩⟩ := trues Z
    · obtain ⟨k, rfl⟩ : ∃ j, k = j + 1 := ⟨k - 1, by rw [List.length_replicate] at size; omega⟩
      obtain rfl : k + 1 = M := by simpa using size
      have one : RoundMeans.runs true 0 (List.replicate (k + 1) true) = [(true, k + 1)] := by simpa [RoundMeans.runs] using runs_trues true [] (k + 1) 0
      rw [one] at blocks ⊢
      have first : e.flows turn start reads R x L c α β (k + 1) = true := blocks _ (List.mem_singleton.2 rfl)
      rw [List.map_singleton, List.prod_singleton, ← chance_first C first fits value inside hψ]
      rfl
    · cases k with
      | zero =>
        have size : S.length = M - 1 := by simp at size; omega
        have one : RoundMeans.runs true 0 (List.replicate 0 true ++ false :: S) = RoundMeans.runs false 0 S := by rw [List.replicate_zero, List.nil_append, RoundMeans.runs, if_pos rfl]
        rw [one] at blocks ⊢
        have later : ∀ k ∈ RoundMeans.runs false 0 S, e.Block turn start reads R x L c α β k.2 := fun k hk => by
          have h := blocks k hk
          rwa [Known, runs_later hk, if_neg Bool.false_ne_true] at h
        rw [← chance_parts C fits value inside S 0 later ready, Nat.zero_add, size]
        refine congrArg after' (funext fun b => ?_)
        have : word b = Until.same z₀ reads 0 b.recs :: Until.equals (M - 1) z₀ reads b.recs := by
          have := Until.same_split z₀ reads b.recs 0 (M - 1)
          rw [show 0 + (M - 1 + 1) = M by omega, Nat.zero_mul, Nat.add_zero] at this
          exact this
        rw [this, List.replicate_zero, List.nil_append, List.nil_append, allZero]
      | succ k =>
        have size : k + 1 + (S.length + 1) = M := by simpa using size
        have one : RoundMeans.runs true 0 (List.replicate (k + 1) true ++ false :: S) = (true, k + 1) :: RoundMeans.runs false 0 S := by
          rw [runs_trues, Nat.zero_add, RoundMeans.runs, if_neg k.succ_ne_zero]
        rw [one] at blocks ⊢
        have first : e.flows turn start reads R x L c α β (k + 1) = true := blocks _ List.mem_cons_self
        have later : ∀ k ∈ RoundMeans.runs false 0 S, e.Block turn start reads R x L c α β k.2 := fun k hk => by
          have h := blocks k (List.mem_cons_of_mem _ hk)
          rwa [Known, runs_later hk, if_neg Bool.false_ne_true] at h
        rw [List.map_cons, List.prod_cons, ← chance_from C first fits value inside later hψ, size, show k + S.length + 1 = M - 1 by omega]
  have bound (b : Branch) : |((e.rule.count [] (word b) : ℕ) : ℝ)| ≤ M + 1 := by
    rw [abs_of_nonneg (Nat.cast_nonneg _)]
    have := (e.rule.count_between [] (word b)).2
    rw [long] at this; exact_mod_cast this
  obtain ⟨⟨_, h1⟩, e1⟩ := sums few fun a ha => List.mem_append_left _ ha
  obtain ⟨⟨_, h2⟩, e2⟩ := sums many fun a ha => List.mem_append_right _ ha
  rw [mean, ← e1, ← e2]
  exact ⟨Model.after_mono h1 bound fun b => by exact_mod_cast (between.count _ (long b)).1, Model.after_mono bound h2 fun b => by exact_mod_cast (between.count _ (long b)).2⟩
end RepeatCalls
end LogicalQ
