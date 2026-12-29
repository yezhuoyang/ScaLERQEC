import LogicalQ.RepeatCalls
import LogicalQ.RoundMeans
import LogicalQ.CurveShare
import LogicalQ.EachRound
import LogicalQ.BackwardsFast
/-!
# From a loop beside its noise to the mean over its rounds

A program repeats a call at most `M + 1` times.  Whether it goes on depends on which results are the same, so the mean of the counter is a mean over `δ`, and all calls have the same noise.

* `rounds_mean`: `𝔼[ rounds ]` is the mean of `Until.count`, a function of `δ`, over `M` rounds without a decision.
* `Until.between`: the kernel compares this function with a sum of terms such as `[δ₁ = δ₂ = 0]`, for every `δ`.
* `rounds_le` and `rounds_ge`: so the mean is between two polynomials of the probabilities for runs of equal results.
-/
namespace LogicalQ
open Noise Noise.Spectrum Noise.Curves Noise.RoundMeans ScalerCore.Clifford

/-! ## Later turns change nothing -/
namespace Noise
theorem Straight.times_add (a : Straight) (d : ℕ) : ∀ k, a.times (k + d + 1) = (a.times k).then (a.times d)
  | 0 => by rw [Nat.zero_add]; rfl
  | k + 1 => by rw [show k + 1 + d + 1 = (k + d + 1) + 1 by omega, Straight.times, Straight.times_add a d k, Straight.times, Straight.then_then]

section
variable {M : Model} {V : Values} {resting : List ℕ} {n : ℕ} {start : Start} {ψ : ScalerCore.Clifford.State} {a : Straight}
/-- What the first turns have said has the same probability after more turns. -/
theorem Deciding.chance_longer (ha : a.Right n) {k l : ℕ} (h : k ≤ l) {φ : (ℕ → Bool) → Bool} (about : About (after (allOps (a.times k).does) { recs := start.length }).recs φ) :
    (Deciding.ends (a.times l).tick).chance M V resting n start ψ [] (fun r _ => φ r = true) = (Deciding.ends (a.times k).tick).chance M V resting n start ψ [] fun r _ => φ r = true := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le h
  cases d with
  | zero => rfl
  | succ d =>
    have bound : ∀ b : Branch, 0 ≤ (if φ b.recs then (1 : ℝ) else 0) ∧ (if φ b.recs then (1 : ℝ) else 0) ≤ 1 := fun b => by split_ifs <;> simp
    have now {c : Straight} (hc : c.Right n) : (Deciding.ends c.tick).chance M V resting n start ψ [] (fun r _ => φ r = true) =
        M.after V resting n c.tick { recs := start.length } (start.branch ψ) fun b => if φ b.recs then 1 else 0 :=
      Model.after_congr hc.tick fun b' h0 _ => holdsIn_results (φ := fun r => φ r = true) h0
    rw [now (ha.times _), now (ha.times _), ← Nat.add_assoc, Straight.times_add, Straight.then_tick, Model.after_then (ha.times k) (ha.times d).tick (B := 1) bound]
    refine Model.after_congr (ha.times k).tick fun b' h0 _ => ?_
    rw [Model.after_congr (ha.times d).tick (g := fun _ => if φ b'.recs then 1 else 0) fun b'' _ hb => by rw [about _ _ hb]]
    exact Model.after_const (ha.times d).tick h0 _
end

/-- How many turns there are: 1, and 1 more for each time that the loop goes on -/
theorem Deciding.turnsOf_sum (again : ℕ → (ℕ → Bool) → Bool) (r : ℕ → Bool) : ∀ left j : ℕ, (Deciding.turnsOf again j left r : ℝ) = 1 + ∑ k ∈ Finset.range left, if Deciding.still again j k r then 1 else 0
  | 0, _ => by simp [Deciding.turnsOf]
  | left + 1, j => by
    rw [Finset.sum_range_succ', Deciding.turnsOf]
    by_cases h : again j r = true
    · have := Deciding.turnsOf_sum again r left (j + 1)
      simp only [h, if_true, Deciding.still, Bool.true_and, Nat.cast_add, Nat.cast_one, this]; ring
    · simp [Deciding.still, h]

theorem after_recs_add (c : List Op) (p : Pos) : (after c p).recs = p.recs + (after c {}).recs := by
  have := after_moved c {} p.recs p.dets
  simp only [Nat.zero_add] at this
  rw [show (⟨p.recs, p.dets⟩ : Pos) = p from rfl] at this
  rw [this, Nat.add_comm]

/-- **A loop makes sense** if its turn does, and if each condition is about the results of the turns before it. -/
theorem Deciding.turns_fine {n z size : ℕ} {a : Straight} (ha : a.Right n) (measures : (after (allOps a.does) {}).recs = size) {again : ℕ → (ℕ → Bool) → Bool} (about : ∀ j, About (z + (j + 1) * size) (again j)) :
    ∀ (left j : ℕ) {p : Pos}, p.recs = z + j * size → (Deciding.turns a again j left).Right n p
  | 0, _, _, _ => ha
  | left + 1, j, p, hp => by
    have next : (after (allOps a.does) p).recs = z + (j + 1) * size := by rw [after_recs_add, hp, measures]; ring
    exact ⟨ha, by rw [next]; exact about j, Deciding.turns_fine ha measures about left (j + 1) next, fun op hop => by simp [allOps] at hop⟩
end Noise

/-! ## How often the program calls -/

/-- **How many calls there are**, if the first results are the same as `done` says, and the next ones as in `z`.  At the end of `z` is the limit. -/
def Until.count (u : Until) (done : List Bool) : List Bool → ℕ
  | [] => 1
  | b :: z => if u.ends (done ++ [b]) then 1 else u.count (done ++ [b]) z + 1

theorem Until.count_turns (u : Until) (z : ℕ) (reads : ℕ × List (List ℕ)) (r : ℕ → Bool) : ∀ left j : ℕ,
    Deciding.turnsOf (u.again z reads) j left r = u.count ((List.range j).map (same z reads · r)) ((List.range' j left).map (same z reads · r))
  | 0, _ => rfl
  | left + 1, j => by
    have next : (List.range j).map (same z reads · r) ++ [same z reads j r] = (List.range (j + 1)).map (same z reads · r) := by rw [List.range_succ, List.map_append]; rfl
    rw [Deciding.turnsOf, List.range'_succ, List.map_cons, Until.count, next, ← Until.count_turns u z reads r left (j + 1)]
    have : u.again z reads j r = !u.ends ((List.range (j + 1)).map (same z reads · r)) := rfl
    rw [this]
    cases u.ends ((List.range (j + 1)).map (same z reads · r)) <;> rfl

/-- What is compared after `N` calls: each bit of a result with the same bit of the one before -/
def Until.changes (z : ℕ) (reads : ℕ × List (List ℕ)) (N : ℕ) : List (List ℕ) := (List.range N).flatMap fun r => reads.2.map fun x => x.map (z + r * reads.1 + ·) ++ if r = 0 then [] else x.map (z + (r - 1) * reads.1 + ·)
/-- The bits of these comparisons -/
def Until.asked (z : ℕ) (reads : ℕ × List (List ℕ)) (N : ℕ) : Asked := { bits := changes z reads N, parts := [], event := .unequal 0 }

theorem zeroParts_range (D : ℕ) : ∀ (N v : ℕ), zeroParts D N v = (List.range N).map fun i => Nat.beq (v / 2 ^ (D * i) % 2 ^ D) 0
  | 0, _ => rfl
  | N + 1, v => by
    rw [zeroParts, zeroParts_range D N, List.range_succ_eq_map, List.map_cons, List.map_map, Nat.mul_zero, pow_zero, Nat.div_one]
    refine congrArg _ (List.map_congr_left fun i _ => ?_)
    simp only [Function.comp, Nat.div_div_eq_div_mul, ← pow_add]
    congr 4; rw [Nat.mul_succ, Nat.add_comm]

theorem Until.changes_length (z : ℕ) (reads : ℕ × List (List ℕ)) (N : ℕ) : (changes z reads N).length = reads.2.length * N := by
  induction N with
  | zero => simp [changes]
  | succ N ih => unfold changes at ih ⊢; rw [List.range_succ, List.flatMap_append, List.length_append, ih]; simp [Nat.mul_succ]
/-- **`δ` in the bits of the comparisons** -/
theorem Until.zeroParts_word (z : ℕ) (reads : ℕ × List (List ℕ)) (N : ℕ) (r : ℕ → Bool) : zeroParts reads.2.length N ((asked z reads N).word r) = (List.range N).map (same z reads · r) := by
  rw [zeroParts_range]
  refine List.map_congr_left fun i hi => ?_
  have hi := List.mem_range.1 hi
  have bit : ∀ x < reads.2.length, ((asked z reads N).word r).testBit (x + reads.2.length * i) =
      xorOf ((reads.2.getD x []).map (z + i * reads.1 + ·) ++ if i = 0 then [] else (reads.2.getD x []).map (z + (i - 1) * reads.1 + ·)) r := fun x hx => by
    have small : x + reads.2.length * i < (changes z reads N).length := by
      rw [changes_length]
      calc _ < reads.2.length * i + reads.2.length := by omega
        _ = reads.2.length * (i + 1) := by ring
        _ ≤ _ := Nat.mul_le_mul_left _ hi
    have at_ := AverageCalls.getD_rows reads.2 (fun r x => x.map (z + r * reads.1 + ·) ++ if r = 0 then [] else x.map (z + (r - 1) * reads.1 + ·)) [] [] hi hx
    rw [Asked.word, Nat.testBit_ofBits, dif_pos (show x + reads.2.length * i < (asked z reads N).bits.length from small)]
    refine (congrArg (xorOf · r) ?_).trans (congrArg (xorOf · r) at_)
    simp only [Nat.add_comm (reads.2.length * i) x]
    rw [List.getD_eq_getElem?_getD]
    exact (congrArg (·.getD []) (List.getElem?_eq_getElem small)).symm
  rw [Until.same, AverageCalls.differ, AverageCalls.any_range reads.2 [], Bool.eq_iff_iff, Nat.beq_eq, Bool.not_eq_true', List.any_eq_false]
  constructor
  · intro h x hx
    have hx := List.mem_range.1 hx
    have := congrArg (Nat.testBit · x) h
    simp only [Nat.testBit_mod_two_pow, hx, decide_true, Bool.true_and, Nat.testBit_div_two_pow, Nat.zero_testBit, bit x hx, xorOf_append] at this
    split_ifs at this ⊢ <;> simpa [xorOf] using this
  · intro h
    refine Nat.eq_of_testBit_eq fun x => ?_
    rw [Nat.testBit_mod_two_pow, Nat.zero_testBit]
    by_cases hx : x < reads.2.length
    · have := h x (List.mem_range.2 hx)
      simp only [hx, decide_true, Bool.true_and, Nat.testBit_div_two_pow, bit x hx, xorOf_append]
      split_ifs at this ⊢ <;> simpa [xorOf] using this
    · simp [hx]

theorem xorOf_same {l : List ℕ} {r r' : ℕ → Bool} (h : ∀ a ∈ l, r a = r' a) : xorOf l r = xorOf l r' := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [xorOf, List.foldr_cons, h a List.mem_cons_self]; exact congrArg _ (ih fun b hb => h b (List.mem_cons_of_mem _ hb))

theorem Until.count_between (u : Until) : ∀ (done z : List Bool), 1 ≤ u.count done z ∧ u.count done z ≤ z.length + 1
  | _, [] => ⟨le_rfl, le_rfl⟩
  | done, b :: z => by
    have := Until.count_between u (done ++ [b]) z
    rw [count, List.length_cons]; split_ifs <;> omega
theorem Until.count_sum (u : Until) (z : List Bool) : (u.count [] z : ℝ) = (((List.range (z.length + 1)).map fun k => (1 : ℝ) * if k < u.count [] z then 1 else 0)).sum := by
  have : ∀ c n : ℕ, c ≤ n → (((List.range n).map fun k => (1 : ℝ) * if k < c then 1 else 0)).sum = c := fun c n h => by
    obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le h
    clear h
    induction d with
    | zero =>
      have : (List.range (c + 0)).map (fun k => (1 : ℝ) * if k < c then 1 else 0) = (List.range (c + 0)).map fun _ => (1 : ℝ) := List.map_congr_left fun k hk => by simp [show k < c by simpa using hk]
      rw [this]; simp
    | succ d ih => rw [← Nat.add_assoc, List.range_succ, List.map_append, List.sum_append, ih]; simp
  exact (this _ _ (u.count_between [] z).2).symm

namespace RepeatCalls
variable {m : ℕ} {e : RepeatCalls m} {turn : Straight} {start : SignSums} {reads : ℕ × List (List ℕ)} {R : Shares} {x : String} {L c α β M : ℕ} {V : Values}

/-- **What the kernel finds**: all operations are possible, a call has so many results, the noise of `M` calls is that of the model, without noise the results are all the same, and the places of the errors are those of one round, `M`
times. -/
noncomputable def flows (e : RepeatCalls m) (turn : Straight) (start : SignSums) (reads : ℕ × List (List ℕ)) (R : Shares) (x : String) (L c α β M : ℕ) : Bool :=
  let all := (turn.times (M - 1)).tick
  let A := Until.asked (start.at 0 []).length reads M
  ((allOps turn.does).all fun op => decide (op.isFault = false ∧ op.physical m)) && decide ((after (allOps turn.does) {}).recs = reads.1) && (reads.2.all fun x => x.all (Nat.blt · reads.1)) && decide (turn.adds = 1) &&
    e.call.noise.fits e.call.data (List.range m) all.circuit && (A.walk start all.does [] || A.settledAll start all.does []) &&
    ((A.quick m (start.at 0 []) all.given all.circuit []).bind fun T => sharesOf T (A.bits.length + A.parts.length) [(x, 1, 1, 1)] L c α β).elim false fun W => decide (W = RoundMeans.rounds reads.2.length R M)

/-- **How likely something about `δ` is**, after `M` calls without a decision -/
theorem chance_rounds (h : e.flows turn start reads R x L c α β M = true) (fits : e.call.data.Fits V) (value : (e.call.noise.values V).number x = V.number x)
    (inside : 0 ≤ V.number x ∧ V.number x ≤ α / β) {ψ : ScalerCore.Clifford.State} (hψ : (start.at 0 []).Of m ψ) (F : List Bool → Bool) :
    (Deciding.ends (turn.times (M - 1)).tick).chance e.call.noise V (List.range m) m (start.at 0 []) ψ [] (fun r _ => F ((List.range M).map (Until.same (start.at 0 []).length reads · r)) = true) =
      G reads.2.length R (V.number x / L) M (fun z => if F z then 1 else 0) 0 := by
  set z₀ := (start.at 0 []).length with hz₀
  simp only [flows, Bool.and_eq_true] at h
  obtain ⟨⟨⟨-, noise⟩, quiet⟩, same⟩ := h
  -- the errors of `M` calls
  generalize found : (Until.asked z₀ reads M).quick m (start.at 0 []) (turn.times (M - 1)).tick.given (turn.times (M - 1)).tick.circuit [] = T at same
  cases T with
  | none => simp at same
  | some T =>
  rw [Option.bind_some] at same
  generalize shares : sharesOf T ((Until.asked z₀ reads M).bits.length + (Until.asked z₀ reads M).parts.length) [(x, 1, 1, 1)] L c α β = W at same
  cases W with
  | none => simp at same
  | some W =>
  obtain rfl : W = _ := of_decide_eq_true same
  have table := Asked.quick_right found
  have terms : Terms.Right [(x, 1, 1, 1)] (e.call.noise.values V) (V.number x) := by simpa [Terms.Right] using value
  obtain ⟨-, small, low, fine, rows⟩ := sharesOf_rows shares terms inside.1 inside.2
  set φ : ℕ → ℕ → Bool := fun d _ => F (zeroParts reads.2.length M d) with hφ
  obtain ⟨c', hc', -, told⟩ := Model.ends_told (Model.fits_right noise) table (fun c' hc => by
      obtain rfl := Option.some.inj ((turn.times (M - 1)).tick.is.symm.trans hc)
      rcases Bool.or_eq_true_iff.1 quiet with h | h
      · exact Asked.known_right table hc (Asked.known_of h)
      · exact Asked.quiet (Asked.settledAll_right h _ _) _) small φ fits fine (s := .eq) (q := likely (fun v => (Until.asked z₀ reads M).reads φ v) (V.number x / L) (RoundMeans.rounds reads.2.length R M) 0) (by
    rw [likely_eq low]
    refine ((prob_flips (N := (Until.asked z₀ reads M).bits.length + (Until.asked z₀ reads M).parts.length) (fun l hl a ha => ?_) ((Until.asked z₀ reads M).reads φ)).trans ?_).symm
    · obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hl
      obtain ⟨b, hb, rfl⟩ := List.mem_map.1 ha
      exact low r hr b hb
    · rw [rows])
  obtain rfl := Option.some.inj ((turn.times (M - 1)).tick.is.symm.trans hc')
  have chance := told ψ hψ []
  have event : (fun r (_ : List Bool) => F ((List.range M).map (Until.same z₀ reads · r)) = true) = (Until.asked z₀ reads M).tells φ := by
    funext r v; exact congrArg (fun z => F z = true) (Until.zeroParts_word z₀ reads M r).symm
  rw [Deciding.chance_ends (by simp) _ [], event]
  refine Eq.trans chance ?_
  rw [likely_over, ← over_rounds]
  refine over_congr (fun v => ?_) _ 0
  simp only [Asked.reads, hφ]
  rw [show 2 ^ (Until.asked z₀ reads M).bits.length = 2 ^ (reads.2.length * M) by rw [← Until.changes_length z₀ reads M]; rfl, zeroParts_mod]

/-- **The mean of the counter is a mean over the rounds.** -/
theorem rounds_mean (h : e.flows turn start reads R x L c α β M = true) (hM : 0 < M) (limit : e.most = M + 1) (fits : e.call.data.Fits V) (value : (e.call.noise.values V).number x = V.number x)
    (inside : 0 ≤ V.number x ∧ V.number x ≤ α / β) {ψ : ScalerCore.Clifford.State} (hψ : (start.at 0 []).Of m ψ) :
    (e.loop turn (start.at 0 []).length reads).rounds ⟨e.call.noise, List.range m, m, start.at 0 []⟩ V ψ = G reads.2.length R (V.number x / L) M (fun z => (e.rule.count [] z : ℝ)) 0 := by
  set z₀ := (start.at 0 []).length with hz₀
  have flow := h
  simp only [flows, Bool.and_eq_true] at h
  obtain ⟨⟨⟨⟨⟨⟨possible, measures⟩, own⟩, one⟩, -⟩, -⟩, -⟩ := h
  have measures := of_decide_eq_true measures
  have ha : turn.Right m := fun op hop => of_decide_eq_true (List.all_eq_true.1 possible op hop)
  have about (j : ℕ) : About (z₀ + (j + 1) * reads.1) (e.rule.again z₀ reads j) := fun r r' h => by
    unfold Until.again
    have : (List.range (j + 1)).map (fun i => Until.same z₀ reads i r) = (List.range (j + 1)).map fun i => Until.same z₀ reads i r' := List.map_congr_left fun i hi => by
      have hi := List.mem_range.1 hi
      have bit (k : ℕ) (hk : k ≤ j) (y : List ℕ) (hy : y ∈ reads.2) : xorOf (y.map (z₀ + k * reads.1 + ·)) r = xorOf (y.map (z₀ + k * reads.1 + ·)) r' := by
        rw [xorOf_map, xorOf_map]
        have small := List.all_eq_true.1 own y hy
        refine xorOf_same fun a ha => ?_
        have : a < reads.1 := Nat.blt_eq.mp (List.all_eq_true.1 small a ha)
        refine h _ ?_
        calc _ < z₀ + (k * reads.1 + reads.1) := by omega
          _ = z₀ + (k + 1) * reads.1 := by ring
          _ ≤ _ := Nat.add_le_add_left (Nat.mul_le_mul_right _ (by omega)) _
      unfold Until.same AverageCalls.differ
      refine congrArg _ (all_any fun y hy => ?_)
      dsimp only
      rw [bit i (by omega) y hy]
      split_ifs with h0
      · rfl
      · simp only [Option.elim_some]; rw [bit (i - 1) (by omega) y hy]
    rw [this]
  have right := Deciding.turns_fine ha measures about M 0 (p := { recs := z₀ }) (by simp)
  have ends := H_split (S := ⟨e.call.noise, List.range m, m, start.at 0 []⟩) (L := e.loop turn (start.at 0 []).length reads) (V := V) (of_decide_eq_true one) (by
    show (Deciding.turns _ _ 0 (e.most - 1)).Right m _
    rw [limit, Nat.add_sub_cancel]; exact right) ψ hψ
  rw [ends, show (e.loop turn (start.at 0 []).length reads).most - 1 = M by show e.most - 1 = M; omega]
  have each (k : ℕ) (hk : k < M) : (e.loop turn (start.at 0 []).length reads).still ⟨e.call.noise, List.range m, m, start.at 0 []⟩ V ψ k =
      G reads.2.length R (V.number x / L) M (fun z => if k + 1 < e.rule.count [] z then 1 else 0) 0 := by
    have event : (fun r (_ : List Bool) => Deciding.still (e.rule.again z₀ reads) 0 k r = true) = fun r _ => decide (k + 1 < e.rule.count [] ((List.range M).map (Until.same z₀ reads · r))) = true := by
      funext r v
      refine propext ?_
      rw [← Deciding.turnsOf_still (left := M) _ r hk, Until.count_turns, decide_eq_true_eq, ← List.range_eq_range']
      rfl
    show (Deciding.ends (turn.times k).tick).chance e.call.noise V (List.range m) m (start.at 0 []) ψ [] (fun r _ => Deciding.still (e.rule.again z₀ reads) 0 k r = true) = _
    rw [← Deciding.chance_longer ha (show k ≤ M - 1 by omega) (Deciding.still_about right hk), event, chance_rounds flow fits value inside hψ fun z => decide (k + 1 < e.rule.count [] z)]
    exact G_congr fun z _ => by simp only [decide_eq_true_eq]
  rw [Finset.sum_congr rfl fun k hk => each k (Finset.mem_range.1 hk)]
  have all : G reads.2.length R (V.number x / L) M (fun z => (e.rule.count [] z : ℝ)) 0 =
      G reads.2.length R (V.number x / L) M (fun z => ((List.range (M + 1)).map fun k => (1 : ℝ) * if k < e.rule.count [] z then 1 else 0).sum) 0 := G_congr fun z hz => by rw [Until.count_sum, hz]
  rw [all, G_sum, List.range_succ_eq_map, List.map_cons, List.sum_cons, List.map_map]
  have first : G reads.2.length R (V.number x / L) M (fun z => if 0 < e.rule.count [] z then (1 : ℝ) else 0) 0 = 1 := (G_congr fun z _ => if_pos (Until.count_between _ _ z).1).trans (G_const 1 _ _)
  rw [first, one_mul]
  congr 1
  rw [range_sum]
  exact congrArg List.sum (List.map_congr_left fun k _ => (one_mul _).symm)
where
  range_sum (n : ℕ) (f : ℕ → ℝ) : ∑ k ∈ Finset.range n, f k = ((List.range n).map f).sum := by
    induction n with
    | zero => simp
    | succ n ih => rw [Finset.sum_range_succ, ih, List.range_succ, List.map_append, List.sum_append]; simp
  all_any {l : List (List ℕ)} {f g : List ℕ → Bool} (h : ∀ a ∈ l, f a = g a) : l.any f = l.any g := by
    induction l with
    | nil => rfl
    | cons a l ih => rw [List.any_cons, List.any_cons, h a List.mem_cons_self, ih fun b hb => h b (List.mem_cons_of_mem _ hb)]
end RepeatCalls
end LogicalQ
