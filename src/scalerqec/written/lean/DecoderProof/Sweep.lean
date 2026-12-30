import DecoderProof.Eliminate
import DecoderProof.OneOutside
/-!
# The steps of an elimination that goes on to the last edge, and of the sweep after it

`Eliminate.lean` has the steps that find a first solution.  Here the elimination does not stop there: it finds out for each edge `e` whether it is in
the basis (`q[e]`), and if it is not, which edges of the basis flip the same detectors.  `a` are the rows, `k[e, d]` says whether the row `d` is in the
sum for the edge `e`, and `c[d]` whether it is in the first solution, which is the second part of `t`.

`first_solution` is the reason why the sweep works: if `T` has the syndrome, the first solution is `T` with the silent set of each edge of `T` that is
outside of the basis.  If this is at most one edge, the sweep has tried `T` itself (`no_more`).
-/
namespace DecoderProof.IR.Named.Sweep
open Table BitRows Eliminate OneTurn Outside

variable {B : Board} {a b t u x s k done q c : Nat → Bool} {T : Choice} {w f : Nat → Nat} {D d e i j p r n m v N : Nat}

/-! ## Before the first edge -/

theorem absent {P : Prop} {f : Nat → Bool} (one : f i = true) (none : ∀ i, i < n → f i = false) (hi : i < n) : P := by rw [none i hi] at one; cases one

theorem no_by {P : Prop} (none : ∀ i, i < n → done i = false ∧ ∀ d, d < D → k (i * D + d) = false) (one : k (i * D + d) = true) (hi : i < n) (hd : d < D) : P := not_by none hi hd one

theorem no_edge {P : Prop} (zero : ∀ d, d < D → ∀ r, r < D + n → a (d * (D + n) + r) = false) (hd : d < D) (hi : i < n) (one : a (d * (D + n) + (D + i)) = true) : P := by
  rw [start_edge zero hd hi] at one; cases one

theorem sum_none {f : Nat → Nat} (none : ∀ v, v < D → c v = false) : (xorAll (between 0 D) fun v => (c v).toNat * f v) = 0 :=
  xorAll_zero fun v m => by rw [none v (mem_between.1 m).2, Bool.toNat_false, Nat.zero_mul]

theorem start_used {f : Nat → Nat} (none : ∀ v, v < D → c v = false) (same : ∀ d, d < p → t d = s d) (ge : D ≤ p) (hr : r < D) :
    (s r).toNat = (t r).toNat ^^^ xorAll (between 0 D) fun v => (c v).toNat * f v := by rw [sum_none none, same r (by omega), Nat.xor_zero]

theorem start_used_edge {f : Nat → Nat} (none : ∀ v, v < D → c v = false) (rest : ∀ v, p ≤ v → v < D + n → t v = false) (le : p ≤ D) (hi : i < n) :
    (t (D + i)).toNat = xorAll (between 0 D) fun v => (c v).toNat * f v := by rw [sum_none none, rest (D + i) (by omega) (by omega)]; rfl

/-! ## The new row -/

/-- The edge that is not done has the least weight among those that are not. -/
theorem chosen (last : Least w done i e m) (full : n ≤ i) (count : (sumAll (between 0 n) fun d => (done d).toNat) = r) (more : r < n) :
    done e = false ∧ ∀ j, j < n → done j = false → w e ≤ w j := least_last (o := 1) last full (fun _ => count) (by decide) more

theorem whole_first {y : Nat} (upto : ∀ d, d < r → (b d).toNat = if d = D + e then 1 else 0) (full : D + n ≤ r) (hd : d < D + n) :
    (b d).toNat ^^^ y = y ^^^ if d = D + e then 1 else 0 := by rw [upto d (by omega), Nat.xor_comm]

theorem whole_step {l : List Nat} (before : ∀ d, d < N → (b d).toNat ^^^ ((if p = d then 1 else 0) ^^^ xorAll l fun v => if v = d then 1 else 0) = f d) (hd : d < N) :
    (if d = p then b p ^^ true else b d).toNat ^^^ (xorAll l fun v => if v = d then 1 else 0) = f d := by
  rw [← before d hd, ← Nat.xor_assoc]
  by_cases h : d = p
  · subst h; rw [if_pos rfl, if_pos rfl]; cases b d <;> rfl
  · rw [if_neg h, if_neg fun e => h e.symm, Nat.xor_zero]

/-- What the row begins as: the detectors of `e`, and `e` itself. -/
abbrev Whole (B : Board) (e d : Nat) : Nat := has B e d ^^^ if d = B.detectors + e then 1 else 0

theorem whole_low (hd : d < B.detectors) : Whole B e d = has B e d := by unfold Whole; rw [if_neg (by omega), Nat.xor_zero]
theorem whole_high [good : B.Good] : Whole B e (B.detectors + i) = if i = e then 1 else 0 := by
  have : (B.detectors + i = B.detectors + e) = (i = e) := propext ⟨fun h => by omega, fun h => by rw [h]⟩
  unfold Whole
  rw [has_eq, if_neg fun h => absurd (good.ends_lt h) (by omega), Nat.zero_xor]
  simp only [this]

theorem new_whole [good : B.Good] (is : ∀ d, d < B.detectors + B.graph.length → (b d).toNat = Whole B e d) (he : e < B.graph.length) (hr : r < B.detectors) :
    (b r).toNat = xorAll (B.near r) fun i => (b (B.detectors + i)).toNat := by
  rw [is r (by omega), whole_low hr, ← near_one he]
  exact xorAll_congr fun i m => by rw [is _ (Nat.add_lt_add_left (Board.mem_near.1 m).1 _), whole_high]

theorem new_only [B.Good] {P : Prop} (is : ∀ d, d < B.detectors + B.graph.length → (b d).toNat = Whole B e d) (hi : i < B.graph.length) (one : b (B.detectors + i) = true) :
    i = e ∨ P := by
  have := is _ (Nat.add_lt_add_left hi _)
  rw [one, whole_high] at this
  by_cases h : i = e
  · exact .inl h
  · rw [if_neg h] at this; cases this

theorem by_now (none : ∀ i, i < n → done i = false → ∀ d, d < D → k (i * D + d) = false) (hi : i < n) (h : done i = false) (hd : d < D) : k (i * D + d) = false := none i hi h d hd

theorem by_left (none : ∀ i, i < n → done i = false → ¬i = e → ∀ d, d < D → k (i * D + d) = false) (hi : i < n) (h : (if i = e then true else done i) = false) (hd : d < D) :
    k (i * D + d) = false := none i hi (was_free h).2 (was_free h).1 d hd

theorem own_none {g : Nat → Nat} (none : ∀ i, i < n → done i = false → ∀ d, d < D → k (i * D + d) = false) (he : e < n) (free : done e = false) (is : ∀ d, d < N → (b d).toNat = Whole B e d) (hd : d < N) :
    Whole B e d = (b d).toNat ^^^ xorAll (between 0 D) fun v => (k (e * D + v)).toNat * g v := by
  rw [sum_none (c := fun v => k (e * D + v)) fun v hv => none e he free v hv, is d hd, Nat.xor_zero]

/-! ## A row is added -/

theorem basis_step (one : ∀ i, i < n → b (D + i) = true → i = e ∨ q i = true) (rows : ∀ d, d < D → ∀ i, i < n → a (d * m + (D + i)) = true → q i = true) (hd : d < D) (hi : i < n)
    (h : (if D + i = r then b r ^^ a (d * m + r) else b (D + i)) = true) : i = e ∨ q i = true := by
  rcases half_some (x := b) (y := fun u => a (d * m + u)) h with h | h
  · exact one i hi h
  · exact .inr (rows d hd i hi h)

theorem by_else {y : Bool} (none : ∀ i, i < n → done i = false → ¬i = e → ∀ d, d < D → k (i * D + d) = false) (hi : i < n) (h : done i = false) (ne : ¬i = e) (hd : d < D) (hp : p < D) :
    (if i * D + d = e * D + p then y else k (i * D + d)) = false := by rw [other_place hd hp ne]; exact none i hi h ne d hd

/-- All edges of a row come before the edge that has been chosen, or are this edge. -/
theorem done_first (order : ∀ i, i < n → ∀ j, j < n → done i = true → done j = false → w i ≤ w j) (is : ∀ i, i < n → q i = true → done i = true) (he : e < n) (free : done e = false)
    (hj : j < n) (h : j = e ∨ q j = true) : w j ≤ w e := by
  rcases h with rfl | h
  · exact Nat.le_refl _
  · exact order j hj e he (is j hj h) free

theorem light_more (light : ∀ i, i < n → ∀ d, d < D → k (i * D + d) = true → ∀ j, j < n → a (d * m + (D + j)) = true → w j ≤ w i)
    (order : ∀ i, i < n → ∀ j, j < n → done i = true → done j = false → w i ≤ w j) (is : ∀ i, i < n → q i = true → done i = true) (he : e < n) (free : done e = false)
    (now : ∀ j, j < n → a (p * m + (D + j)) = true → j = e ∨ q j = true) (hi : i < n) (hd : d < D) (hp : p < D) (h : (if i * D + d = e * D + p then true else k (i * D + d)) = true)
    (hj : j < n) (one : a (d * m + (D + j)) = true) : w j ≤ w i := by
  by_cases l : i * D + d = e * D + p
  · obtain ⟨rfl, rfl⟩ := (same_place hd hp).mp l
    exact done_first order is he free hj (now j hj one)
  · rw [if_neg l] at h; exact light i hi d hd h j hj one

/-- The rows have only edges of the basis. -/
theorem light_added (light : ∀ i, i < n → ∀ d, d < D → k (i * D + d) = true → ∀ j, j < n → a (d * m + (D + j)) = true → w j ≤ w i)
    (h : (if i * D + d = e * D + p then true else k (i * D + d)) = true) (order : ∀ i, i < n → ∀ j, j < n → done i = true → done j = false → w i ≤ w j) (is : ∀ i, i < n → q i = true → done i = true) (he : e < n) (free : done e = false)
    (rows : ∀ d, d < D → ∀ i, i < n → a (d * m + (D + i)) = true → q i = true) (hi : i < n) (hd : d < D) (hp : p < D) (hj : j < n) (one : a (d * m + (D + j)) = true) : w j ≤ w i :=
  light_more light order is he free (fun j hj one => .inr (rows p hp j hj one)) hi hd hp h hj one

theorem not_new (free : done e = false) (one : done i = true) : ¬i = e := fun h => by rw [h, free] at one; cases one

theorem span_new {y : Bool} (span : ∀ i, i < n → done i = true → ∀ u, u < D → has B i u = xorAll (between 0 D) fun d => (k (i * D + d)).toNat * (a (d * m + u)).toNat) (free : done e = false)
    (hi : i < n) (one : done i = true) (hp : p < D) (hr : r < D) :
    has B i r = xorAll (between 0 D) fun d => (if i * D + d = e * D + p then y else k (i * D + d)).toNat * (a (d * m + r)).toNat := by
  rw [span i hi one r hr]; exact xorAll_congr fun d l => by rw [other_place (mem_between.1 l).2 hp (not_new free one)]

theorem basis_new {y : Bool} (span : ∀ i, i < n → q i = true → ∀ j, j < n → (if j = i then 1 else 0) = xorAll (between 0 D) fun d => (k (i * D + d)).toNat * (a (d * m + (D + j))).toNat)
    (is : ∀ i, i < n → q i = true → done i = true) (free : done e = false) (hi : i < n) (one : q i = true) (hp : p < D) (hj : j < n) :
    (if j = i then 1 else 0) = xorAll (between 0 D) fun d => (if i * D + d = e * D + p then y else k (i * D + d)).toNat * (a (d * m + (D + j))).toNat := by
  rw [span i hi one j hj]; exact xorAll_congr fun d l => by rw [other_place (mem_between.1 l).2 hp (not_new free (is i hi one))]

theorem own_more (h : ∀ j, j < N → Whole B e j = (b j).toNat ^^^ (if j < r then 1 else 0) * (a (d * m + j)).toNat ^^^ xorAll (between 0 D) fun v => (k (e * D + v)).toNat * (a (v * m + j)).toNat)
    (all : N ≤ r) (none : ∀ v, d ≤ v → v < D → k (e * D + v) = false) (hd : d < D) (hj : j < N) :
    Whole B e j = (b j).toNat ^^^ xorAll (between 0 D) fun v => (if e * D + v = e * D + d then true else k (e * D + v)).toNat * (a (v * m + j)).toNat := by
  rw [same_sum, h j hj, if_pos (by omega), Nat.one_mul, more_rows (k := k) (f := fun v => a (v * m + j)) hd (none d (Nat.le_refl d) hd), Nat.xor_assoc]

/-! ## The edge has a new row, or none -/

theorem before_last (before : ∀ v, v < d → a (v * m + v) = true → b v = false) (all : D ≤ d) (hv : v < D) (one : a (v * m + v) = true) : b v = false := before v (by omega) one

theorem unused_sum (first : First b D r p) (hp : p < D) (on : ∀ v, v < D → c v = true → a (v * m + v) = true) (before : ∀ v, v < d → a (v * m + v) = true → b v = false) (all : D ≤ d) :
    c p = false := by
  cases h : c p with
  | false => rfl
  | true => have := before p (by omega) (on p hp h); rw [(first_last first hp).1] at this; cases this

theorem still_done (is : ∀ i, i < n → q i = true → done i = true) (hi : i < n) (one : q i = true) : (if i = e then true else done i) = true := by
  rw [is i hi one]; split <;> rfl

theorem count_next (count : (sumAll (between 0 n) fun d => (done d).toNat) = r) (he : e < n) (new : done e = false) :
    (sumAll (between 0 n) fun d => (if d = e then true else done d).toNat) = r + 1 := by rw [sum_more he new, count]

theorem span_empty (span : ∀ i, i < n → done i = true → ∀ u, u < B.detectors → has B i u = xorAll (between 0 B.detectors) fun d => (k (i * B.detectors + d)).toNat * (a (d * m + u)).toNat)
    (own : ∀ j, j < B.detectors + n → Whole B e j = (b j).toNat ^^^ xorAll (between 0 B.detectors) fun d => (k (e * B.detectors + d)).toNat * (a (d * m + j)).toNat)
    (none : ∀ u, u < B.detectors → b u = false) (hi : i < n) (one : (if i = e then true else done i) = true) (hr : r < B.detectors) :
    has B i r = xorAll (between 0 B.detectors) fun d => (k (i * B.detectors + d)).toNat * (a (d * m + r)).toNat := by
  rcases was_done one with rfl | ⟨_, h⟩
  · rw [← whole_low hr, own r (by omega), none r hr, Bool.toNat_false, Nat.zero_xor]
  · exact span i hi h r hr

/-! ## The new row is written -/

theorem write_basis (rows : ∀ v, v < D → ∀ i, i < n → a (v * (D + n) + (D + i)) = true → i = e ∨ q i = true) (one : ∀ i, i < n → b (D + i) = true → i = e ∨ q i = true) (hr : r < D + n)
    (hv : v < D) (hi : i < n) (h : (if v * (D + n) + (D + i) = p * (D + n) + r then b r else a (v * (D + n) + (D + i))) = true) : i = e ∨ q i = true := by
  split at h
  · rename_i l
    rw [← ((same_place (by omega) hr).mp l).2] at h; exact one i hi h
  · exact rows v hv i hi h

theorem unused_rows {y : Bool} (unused : c p = false) (hj : j < m) (hr : r < m) :
    (xorAll (between 0 D) fun d => (c d).toNat * (if d * m + j = p * m + r then y else a (d * m + j)).toNat) = xorAll (between 0 D) fun d => (c d).toNat * (a (d * m + j)).toNat := by
  refine xorAll_congr fun d _ => ?_
  by_cases h : d = p
  · rw [h, unused, Bool.toNat_false, Nat.zero_mul, Nat.zero_mul]
  · rw [other_place hj hr h]

theorem used_write {y : Bool} (is : ∀ j, j < D → (s j).toNat = (t j).toNat ^^^ xorAll (between 0 D) fun v => (c v).toNat * (a (v * m + j)).toNat) (unused : c p = false) (all : D ≤ m)
    (hr : r < m) (hj : j < D) : (s j).toNat = (t j).toNat ^^^ xorAll (between 0 D) fun v => (c v).toNat * (if v * m + j = p * m + r then y else a (v * m + j)).toNat := by
  rw [unused_rows unused (by omega) hr]; exact is j hj

theorem used_write_edge {y : Bool} (is : ∀ i, i < n → (t (D + i)).toNat = xorAll (between 0 D) fun v => (c v).toNat * (a (v * (D + n) + (D + i))).toNat) (unused : c p = false)
    (hr : r < D + n) (hi : i < n) : (t (D + i)).toNat = xorAll (between 0 D) fun v => (c v).toNat * (if v * (D + n) + (D + i) = p * (D + n) + r then y else a (v * (D + n) + (D + i))).toNat := by
  rw [unused_rows unused (by omega) hr]; exact is i hi

theorem write_left {y : Bool} (free : ∀ v, v < D → ¬v = p → a (v * (D + n) + v) = true → t v = false) (hr : r < D + n) (hv : v < D) (ne : ¬v = p)
    (one : (if v * (D + n) + v = p * (D + n) + r then y else a (v * (D + n) + v)) = true) : t v = false := free v hv ne (by rwa [other_place (by omega) hr ne] at one)

theorem write_used (on : ∀ v, v < D → c v = true → a (v * (D + n) + v) = true) (unused : c p = false) (hr : r < D + n) (hv : v < D) (h : c v = true) {y : Bool} :
    (if v * (D + n) + v = p * (D + n) + r then y else a (v * (D + n) + v)) = true := by
  rw [other_place (by omega) hr fun e => by rw [e, unused] at h; cases h]; exact on v hv h

theorem write_light {y : Bool} (light : ∀ i, i < n → ∀ d, d < D → k (i * D + d) = true → ∀ j, j < n → a (d * (D + n) + (D + j)) = true → w j ≤ w i) (unused : ∀ i, i < n → k (i * D + p) = false)
    (hr : r < D + n) (hi : i < n) (hd : d < D) (h : k (i * D + d) = true) (hj : j < n) (one : (if d * (D + n) + (D + j) = p * (D + n) + r then y else a (d * (D + n) + (D + j))) = true) : w j ≤ w i := by
  rw [other_place (by omega) hr fun e => by rw [e, unused i hi] at h; cases h] at one; exact light i hi d hd h j hj one

theorem write_span {y : Bool} (span : ∀ i, i < n → done i = true → ∀ u, u < D → has B i u = xorAll (between 0 D) fun d => (k (i * D + d)).toNat * (a (d * m + u)).toNat)
    (unused : ∀ i, i < n → k (i * D + p) = false) (all : D ≤ m) (hr : r < m) (hi : i < n) (one : done i = true) (hj : j < D) :
    has B i j = xorAll (between 0 D) fun d => (k (i * D + d)).toNat * (if d * m + j = p * m + r then y else a (d * m + j)).toNat := by
  rw [unused_row (unused i hi) (by omega) hr]; exact span i hi one j hj

theorem write_edges {y : Bool} (span : ∀ i, i < n → q i = true → ∀ j, j < n → (if j = i then 1 else 0) = xorAll (between 0 D) fun d => (k (i * D + d)).toNat * (a (d * (D + n) + (D + j))).toNat)
    (unused : ∀ i, i < n → k (i * D + p) = false) (hr : r < D + n) (hi : i < n) (one : q i = true) (hj : j < n) :
    (if j = i then 1 else 0) = xorAll (between 0 D) fun d => (k (i * D + d)).toNat * (if d * (D + n) + (D + j) = p * (D + n) + r then y else a (d * (D + n) + (D + j))).toNat := by
  rw [unused_row (unused i hi) (by omega) hr]; exact span i hi one j hj

theorem write_own {y : Bool} (own : ∀ j, j < N → Whole B e j = (b j).toNat ^^^ xorAll (between 0 D) fun d => (k (e * D + d)).toNat * (a (d * N + j)).toNat)
    (unused : ∀ i, i < n → k (i * D + p) = false) (hr : r < N) (he : e < n) (hj : j < N) :
    Whole B e j = (b j).toNat ^^^ xorAll (between 0 D) fun d => (k (e * D + d)).toNat * (if d * N + j = p * N + r then y else a (d * N + j)).toNat := by
  rw [unused_row (unused e he) hj hr]; exact own j hj

/-! ## The first solution takes the new row -/

theorem edge_sum_step (h : ∀ i, i < n → (t (D + i)).toNat ^^^ (if D + i < r then 1 else 0) * (a (p * m + (D + i))).toNat = f i) (hi : i < n) :
    (if D + i = r then t r ^^ a (p * m + r) else t (D + i)).toNat ^^^ (if D + i < r + 1 then 1 else 0) * (a (p * m + (D + i))).toNat = f i := by
  rw [half_step (x := t) (y := fun u => a (p * m + u))]; exact h i hi

theorem taken_free (free : ∀ v, v < D → ¬v = p → a (v * m + v) = true → t v = false) (upto : ∀ j, j < i → a (p * m + j) = b j) (full : D + n ≤ i)
    (before : ∀ v, v < D → ¬v = p → a (v * m + v) = true → b v = false) (hv : v < D) (ne : ¬v = p) (one : a (v * m + v) = true) :
    (if v = r then t r ^^ a (p * m + r) else t v) = false :=
  half_none (x := t) (y := fun u => a (p * m + u)) (free v hv ne one) ((upto v (by omega)).trans (before v hv ne one))

theorem free_last (free : ∀ v, v < D → ¬v = p → a (v * m + v) = true → t v = false) (now : t p = false) (hv : v < D) (one : a (v * m + v) = true) : t v = false := by
  by_cases h : v = p
  · rw [h, now]
  · exact free v hv h one

theorem used_more (is : ∀ j, j < D → (s j).toNat = (t j).toNat ^^^ (if j < r then 1 else 0) * (a (p * m + j)).toNat ^^^ xorAll (between 0 D) fun v => (c v).toNat * (a (v * m + j)).toNat)
    (all : D + n ≤ r) (unused : c p = false) (hp : p < D) (hj : j < D) :
    (s j).toNat = (t j).toNat ^^^ xorAll (between 0 D) fun v => (if v = p then true else c v).toNat * (a (v * m + j)).toNat := by
  have more := more_rows (k := c) (i := 0) (d := p) (D := D) (f := fun v => a (v * m + j)) hp (by simpa using unused)
  simp only [Nat.zero_mul, Nat.zero_add] at more
  rw [is j hj, if_pos (by omega), Nat.one_mul, more, Nat.xor_assoc]

theorem used_more_edge (is : ∀ i, i < n → (t (D + i)).toNat ^^^ (if D + i < r then 1 else 0) * (a (p * m + (D + i))).toNat = xorAll (between 0 D) fun v => (c v).toNat * (a (v * m + (D + i))).toNat)
    (all : D + n ≤ r) (unused : c p = false) (hp : p < D) (hi : i < n) :
    (t (D + i)).toNat = xorAll (between 0 D) fun v => (if v = p then true else c v).toNat * (a (v * m + (D + i))).toNat := by
  have more := more_rows (k := c) (i := 0) (d := p) (D := D) (f := fun v => a (v * m + (D + i))) hp (by simpa using unused)
  simp only [Nat.zero_mul, Nat.zero_add] at more
  rw [more, ← is i hi, if_pos (by omega), Nat.one_mul, Nat.xor_comm, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

theorem used_on (on : ∀ v, v < D → c v = true → a (v * m + v) = true) (now : a (p * m + p) = true) (hv : v < D) (h : (if v = p then true else c v) = true) : a (v * m + v) = true := by
  rcases was_done h with rfl | ⟨_, h⟩
  · exact now
  · exact on v hv h

/-! ## After the edge -/

theorem basis_last (rows : ∀ v, v < D → ∀ i, i < n → a (v * m + (D + i)) = true → i = e ∨ q i = true) (hv : v < D) (hi : i < n) (one : a (v * m + (D + i)) = true) :
    (if i = e then true else q i) = true := by
  rcases rows v hv i hi one with h | h
  · rw [if_pos h]
  · rw [h]; split <;> rfl

/-- The rows have only edges of the basis, and `e`, which is one of them now. -/
theorem light_new (light : ∀ i, i < n → ∀ d, d < D → k (i * D + d) = true → ∀ j, j < n → a (d * m + (D + j)) = true → w j ≤ w i)
    (h : (if i * D + d = e * D + p then true else k (i * D + d)) = true) (order : ∀ i, i < n → ∀ j, j < n → done i = true → done j = false → w i ≤ w j) (is : ∀ i, i < n → q i = true → done i = true) (he : e < n) (free : done e = false)
    (rows : ∀ d, d < D → ∀ i, i < n → a (d * m + (D + i)) = true → i = e ∨ q i = true) (hi : i < n) (hd : d < D) (hp : p < D) (hj : j < n) (one : a (d * m + (D + j)) = true) : w j ≤ w i :=
  light_more light order is he free (rows p hp) hi hd hp h hj one

theorem basis_done (is : ∀ i, i < n → q i = true → done i = true) (hi : i < n) (one : (if i = e then true else q i) = true) : (if i = e then true else done i) = true := by
  rcases was_done one with rfl | ⟨_, h⟩
  · rw [if_pos rfl]
  · exact still_done is hi h

theorem by_last {y : Bool} (none : ∀ i, i < n → done i = false → ¬i = e → ∀ d, d < D → k (i * D + d) = false) (hi : i < n) (h : (if i = e then true else done i) = false) (hd : d < D) (hp : p < D) :
    (if i * D + d = e * D + p then y else k (i * D + d)) = false := by_else none hi (was_free h).2 (was_free h).1 hd hp

theorem span_more (span : ∀ i, i < n → done i = true → ∀ u, u < B.detectors → has B i u = xorAll (between 0 B.detectors) fun d => (k (i * B.detectors + d)).toNat * (a (d * m + u)).toNat)
    (own : ∀ j, j < B.detectors + n → Whole B e j = (b j).toNat ^^^ xorAll (between 0 B.detectors) fun d => (k (e * B.detectors + d)).toNat * (a (d * m + j)).toNat)
    (upto : ∀ j, j < r → a (p * m + j) = b j) (all : B.detectors + n ≤ r) (unused : ∀ i, i < n → k (i * B.detectors + p) = false) (he : e < n) (hp : p < B.detectors) (free : done e = false)
    (hi : i < n) (one : (if i = e then true else done i) = true) (hj : j < B.detectors) :
    has B i j = xorAll (between 0 B.detectors) fun d => (if i * B.detectors + d = e * B.detectors + p then true else k (i * B.detectors + d)).toNat * (a (d * m + j)).toNat := by
  rcases was_done one with rfl | ⟨_, h⟩
  · rw [same_sum, more_rows (k := k) (f := fun d => a (d * m + j)) hp (unused i he), upto j (by omega), ← own j (by omega), whole_low hj]
  · exact span_new span free hi h hp hj

theorem edges_more [B.Good] (span : ∀ i, i < n → q i = true → ∀ j, j < n → (if j = i then 1 else 0) = xorAll (between 0 B.detectors) fun d => (k (i * B.detectors + d)).toNat * (a (d * m + (B.detectors + j))).toNat)
    (own : ∀ j, j < B.detectors + n → Whole B e j = (b j).toNat ^^^ xorAll (between 0 B.detectors) fun d => (k (e * B.detectors + d)).toNat * (a (d * m + j)).toNat)
    (upto : ∀ j, j < r → a (p * m + j) = b j) (all : B.detectors + n ≤ r) (unused : ∀ i, i < n → k (i * B.detectors + p) = false) (he : e < n) (hp : p < B.detectors)
    (is : ∀ i, i < n → q i = true → done i = true) (free : done e = false) (hi : i < n) (one : (if i = e then true else q i) = true) (hj : j < n) :
    (if j = i then 1 else 0) = xorAll (between 0 B.detectors) fun d => (if i * B.detectors + d = e * B.detectors + p then true else k (i * B.detectors + d)).toNat * (a (d * m + (B.detectors + j))).toNat := by
  rcases was_done one with rfl | ⟨_, h⟩
  · rw [same_sum, more_rows (k := k) (f := fun d => a (d * m + (B.detectors + j))) hp (unused i he), upto _ (by omega), ← own _ (by omega), whole_high]
  · exact basis_new span is free hi h hp hj

/-! ## The first solution -/

/-- The edges of the first solution flip what is not left of the syndrome. -/
theorem left_sum [B.Good] (row : ∀ d, d < B.detectors → ∀ r, r < B.detectors → (a (d * m + r)).toNat = xorAll (B.near r) fun i => (a (d * m + (B.detectors + i))).toNat)
    (low : ∀ j, j < B.detectors → (s j).toNat = (t j).toNat ^^^ xorAll (between 0 B.detectors) fun v => (c v).toNat * (a (v * m + j)).toNat)
    (high : ∀ i, i < B.graph.length → (t (B.detectors + i)).toNat = xorAll (between 0 B.detectors) fun v => (c v).toNat * (a (v * m + (B.detectors + i))).toNat) (hr : r < B.detectors) :
    (s r).toNat = (t r).toNat ^^^ xorAll (B.near r) fun i => (t (B.detectors + i)).toNat := by
  rw [low r hr, xorAll_congr (l := B.near r) fun i l => high i (Board.mem_near.1 l).1, xorAll_swap]
  exact congrArg _ (xorAll_congr fun v l => by rw [row v (mem_between.1 l).2 r hr, bit_sum])

theorem nothing_left [B.Good] (row : ∀ d, d < B.detectors → ∀ r, r < B.detectors → (a (d * m + r)).toNat = xorAll (B.near r) fun i => (a (d * m + (B.detectors + i))).toNat)
    (low : ∀ d, d < B.detectors → ∀ r, r < d → a (d * m + r) = false)
    (none : ∀ d, d < B.detectors → a (d * m + d) = false → ∀ r, r < B.detectors → a (d * m + r) = false)
    (one : ∀ j, j < B.detectors → (s j).toNat = (t j).toNat ^^^ xorAll (between 0 B.detectors) fun v => (c v).toNat * (a (v * m + j)).toNat)
    (two : ∀ i, i < B.graph.length → (t (B.detectors + i)).toNat = xorAll (between 0 B.detectors) fun v => (c v).toNat * (a (v * m + (B.detectors + i))).toNat)
    (free : ∀ d, d < B.detectors → a (d * m + d) = true → t d = false) (count : (sumAll (between 0 B.graph.length) fun i => (done i).toNat) = n)
    (span : ∀ i, i < B.graph.length → done i = true → ∀ r, r < B.detectors → has B i r = xorAll (between 0 B.detectors) fun d => (k (i * B.detectors + d)).toNat * (a (d * m + r)).toNat)
    (le : n ≤ B.graph.length) (ge : B.graph.length ≤ n) (happened : ∀ r, r < B.detectors → (s r).toNat = xorAll (B.near r) fun i => (T i).toNat) (hr : r < B.detectors) : t r = false :=
  nothing (o := 1) low none free (fun _ hr => left_sum row one two hr) (fun h => nomatch h) (fun _ => count) (fun _ => span) le ge happened hr

/-! ## The sweep -/

/-- What the sweep tries for the edge `e`: the first solution, with `e` and the edges of its rows. -/
abbrev Tried (D m : Nat) (t k a : Nat → Bool) (e j : Nat) : Nat :=
  ((t (D + j)).toNat ^^^ if j = e then 1 else 0) ^^^ xorAll (between 0 D) fun d => (k (e * D + d)).toNat * (a (d * m + (D + j))).toNat

theorem count_most (is : m = sumAll (between 0 r) fun d => (x d).toNat) : m ≤ r := by
  have (l : List Nat) : (sumAll l fun d => (x d).toNat) ≤ l.length := by
    induction l with
    | nil => exact Nat.le_refl _
    | cons d l ih => have := Bool.toNat_le (x d); rw [sumAll_cons, List.length_cons]; omega
  have := this (between 0 r)
  rwa [length_between, ← is] at this

theorem count_one {y : Bool} (is : m = sumAll (between 0 r) fun d => (x d).toNat) (one : y = true) (less : r < n) (small : n < 1073741824) :
    (m + 1) % 4294967296 = sumAll (between 0 (r + 1)) fun d => (if d = r then y else x d).toNat := by
  have := count_most is
  rw [Nat.mod_eq_of_lt (by omega), sum_next, if_pos rfl, one, is]
  exact congrArg (· + 1) (sumAll_in fun d _ l => by rw [if_neg (by omega)])

theorem count_none {y : Bool} (is : m = sumAll (between 0 r) fun d => (x d).toNat) (none : y = false) : m = sumAll (between 0 (r + 1)) fun d => (if d = r then y else x d).toNat := by
  rw [sum_next, if_pos rfl, none, is]
  exact sumAll_in fun d _ l => by rw [if_neg (by omega)]

theorem count_up (is : m = sumAll (between 0 r) fun d => (x d).toNat) (one : x r = true) (less : r < n) (small : n < 1073741824) :
    (m + 1) % 4294967296 = sumAll (between 0 (r + 1)) fun d => (x d).toNat := by
  have := count_most is
  rw [Nat.mod_eq_of_lt (by omega), sum_next, one, is]; rfl
theorem count_same (is : m = sumAll (between 0 r) fun d => (x d).toNat) (none : x r = false) : m = sumAll (between 0 (r + 1)) fun d => (x d).toNat := by rw [sum_next, none, is]; rfl
theorem count_all (is : m = sumAll (between 0 r) fun d => (x d).toNat) (le : r ≤ n) (ge : n ≤ r) : m = sumAll (between 0 n) fun d => (x d).toNat := by
  rw [is, Nat.le_antisymm le ge]

theorem count_first {y : Nat → Bool} (is : m = sumAll (between 0 r) fun d => (x d).toNat) (same : ∀ j, j < r → x j = y (D + j)) (le : r ≤ n) (ge : n ≤ r) :
    m ≤ sumAll (between 0 n) fun d => (y (D + d)).toNat := by
  obtain rfl := Nat.le_antisymm le ge
  rw [is]; exact Nat.le_of_eq (sumAll_in fun d _ l => by rw [same d l])

theorem start_solution [B.Good] (row : ∀ d, d < B.detectors → ∀ r, r < B.detectors → (a (d * m + r)).toNat = xorAll (B.near r) fun i => (a (d * m + (B.detectors + i))).toNat)
    (low : ∀ j, j < B.detectors → (s j).toNat = (t j).toNat ^^^ xorAll (between 0 B.detectors) fun v => (c v).toNat * (a (v * m + j)).toNat)
    (high : ∀ i, i < B.graph.length → (t (B.detectors + i)).toNat = xorAll (between 0 B.detectors) fun v => (c v).toNat * (a (v * m + (B.detectors + i))).toNat)
    (empty : ∀ r, r < p → t r = false) (full : B.detectors ≤ p) (same : ∀ j, j < n → x j = t (B.detectors + j)) (ge : B.graph.length ≤ n) (hr : r < B.detectors) :
    (s r).toNat = xorAll (B.near r) fun i => (x i).toNat := by
  rw [left_sum row low high hr, empty r (by omega), Bool.toNat_false, Nat.zero_xor]
  exact xorAll_congr fun i l => by rw [same i (Nat.lt_of_lt_of_le (Board.mem_near.1 l).1 ge)]

theorem try_first (upto : ∀ j, j < r → (u j).toNat = (t (D + j)).toNat ^^^ if j = e then 1 else 0) (hj : j < r + 1) :
    (if j = r then ((t (D + r)).toNat ^^^ if r ^^^ e < 1 then 1 else 0) % 2 == 1 else u j).toNat = (t (D + j)).toNat ^^^ if j = e then 1 else 0 := by
  by_cases h : j = r
  · subst h
    have : (j ^^^ e < 1) = (j = e) := decide_eq_decide.1 equal_words |> propext
    rw [if_pos rfl]; simp only [this]
    by_cases l : j = e <;> cases t (D + j) <;> simp [l]
  · rw [if_neg h]; exact upto j (by omega)

theorem try_start {g : Nat → Nat} (upto : ∀ j, j < r → (u j).toNat = f j) (ge : n ≤ r) (hj : j < n) : (u j).toNat = f j ^^^ xorAll (between 0 0) g := by
  rw [upto j (by omega)]; exact (Nat.xor_zero _).symm

theorem try_skip (is : ∀ j, j < n → (u j).toNat = f j ^^^ xorAll (between 0 d) fun v => (k (e * D + v)).toNat * (a (v * m + (D + j))).toNat) (no : k (e * D + d) = false) (hj : j < n) :
    (u j).toNat = f j ^^^ xorAll (between 0 (d + 1)) fun v => (k (e * D + v)).toNat * (a (v * m + (D + j))).toNat := by
  rw [xor_next, no, Bool.toNat_false, Nat.zero_mul, Nat.xor_zero]; exact is j hj

theorem try_step (h : ∀ j, j < n → (u j).toNat ^^^ (if j < r then 1 else 0) * (a (d * m + (D + j))).toNat = f j) (hj : j < n) :
    (if j = r then u r ^^ a (d * m + (D + r)) else u j).toNat ^^^ (if j < r + 1 then 1 else 0) * (a (d * m + (D + j))).toNat = f j := by
  rw [half_step (x := u) (y := fun j => a (d * m + (D + j)))]; exact h j hj

theorem try_added (h : ∀ j, j < n → (u j).toNat ^^^ (if j < r then 1 else 0) * (a (d * m + (D + j))).toNat = f j ^^^ xorAll (between 0 d) fun v => (k (e * D + v)).toNat * (a (v * m + (D + j))).toNat)
    (all : n ≤ r) (yes : k (e * D + d) = true) (hj : j < n) :
    (u j).toNat = f j ^^^ xorAll (between 0 (d + 1)) fun v => (k (e * D + v)).toNat * (a (v * m + (D + j))).toNat := by
  rw [xor_next, yes, Bool.toNat_true, Nat.one_mul, ← Nat.xor_assoc, ← h j hj, if_pos (by omega), Nat.one_mul, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

theorem try_all {g : Nat → Nat → Nat} (is : ∀ j, j < n → (u j).toNat = f j ^^^ xorAll (between 0 r) (g j)) (le : r ≤ D) (ge : D ≤ r) : ∀ j, j < n → (u j).toNat = f j ^^^ xorAll (between 0 D) (g j) := by
  obtain rfl := Nat.le_antisymm le ge; exact is

/-- What is tried flips the same detectors. -/
theorem tried_syndrome [B.Good] (row : ∀ d, d < B.detectors → ∀ r, r < B.detectors → (a (d * m + r)).toNat = xorAll (B.near r) fun i => (a (d * m + (B.detectors + i))).toNat)
    (low : ∀ j, j < B.detectors → (s j).toNat = (t j).toNat ^^^ xorAll (between 0 B.detectors) fun v => (c v).toNat * (a (v * m + j)).toNat)
    (high : ∀ i, i < B.graph.length → (t (B.detectors + i)).toNat = xorAll (between 0 B.detectors) fun v => (c v).toNat * (a (v * m + (B.detectors + i))).toNat)
    (empty : ∀ r, r < p → t r = false) (full : B.detectors ≤ p) (count : (sumAll (between 0 B.graph.length) fun i => (done i).toNat) = n) (le : n ≤ B.graph.length) (ge : B.graph.length ≤ n)
    (span : ∀ i, i < B.graph.length → done i = true → ∀ r, r < B.detectors → has B i r = xorAll (between 0 B.detectors) fun d => (k (i * B.detectors + d)).toNat * (a (d * m + r)).toNat)
    (he : e < B.graph.length) (hr : r < B.detectors) : (s r).toNat = xorAll (B.near r) fun j => Tried B.detectors m t k a e j := by
  have done := all_done (n := B.graph.length) (done := done) (by omega) e he
  rw [left_sum row low high hr, empty r (by omega), Bool.toNat_false, Nat.zero_xor, xorAll_xor, xorAll_xor, near_one he, span e he done r hr, xorAll_swap,
    xorAll_congr (l := between 0 B.detectors) (f := fun j => xorAll (B.near r) _) (g := fun d => (k (e * B.detectors + d)).toNat * (a (d * m + r)).toNat) fun v l =>
      (bit_sum ..).symm.trans (congrArg _ (row v (mem_between.1 l).2 r hr).symm), Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

theorem copy_more (upto : ∀ j, j < r → x j = u j) (hj : j < r + 1) : (if j = r then u r else x j) = u j := by
  by_cases h : j = r
  · rw [if_pos h, h]
  · rw [if_neg h]; exact upto j (by omega)

theorem taken_syndrome [B.Good] {g : Nat → Nat} (is : ∀ r, r < B.detectors → (s r).toNat = xorAll (B.near r) g) (all : ∀ j, j < p → (u j).toNat = g j) (same : ∀ j, j < n → x j = u j) (ge : B.graph.length ≤ n)
    (ge' : B.graph.length ≤ p) (hr : r < B.detectors) : (s r).toNat = xorAll (B.near r) fun i => (x i).toNat := by
  rw [is r hr]
  refine xorAll_congr fun i l => ?_
  have := (Board.mem_near.1 l).1
  rw [same i (by omega), all i (by omega)]

theorem taken_count (is : m = sumAll (between 0 r) fun d => (u d).toNat) (same : ∀ j, j < p → x j = u j) (le : r ≤ n) (ge : n ≤ r) (all : n ≤ p) : m = sumAll (between 0 n) fun d => (x d).toNat := by
  obtain rfl := Nat.le_antisymm le ge
  rw [is]; exact sumAll_in fun d _ l => by rw [same d (by omega)]

theorem best_more {g : Nat → Nat → Nat} {least m : Nat} (before : ∀ i, i < e → N ≤ sumAll (between 0 n) (g i)) (less : least ≤ N) (now : least ≤ m) (is : m = sumAll (between 0 r) fun d => (u d).toNat)
    (all : ∀ j, j < n → (u j).toNat = g e j) (le : r ≤ n) (ge : n ≤ r) (hi : i < e + 1) : least ≤ sumAll (between 0 n) (g i) := by
  rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hi) with l | rfl
  · exact Nat.le_trans less (before i l)
  · obtain rfl := Nat.le_antisymm le ge
    rw [is] at now
    exact Nat.le_trans now (Nat.le_of_eq (sumAll_in fun d _ l => all d l))

/-! ## The answer -/

theorem flips_one (is : m = xorAll (between 0 r) fun d => (x d).toNat * f d) (one : x r = true) : m ^^^ f r = xorAll (between 0 (r + 1)) fun d => (x d).toNat * f d := by
  rw [xor_next, one, is, Bool.toNat_true, Nat.one_mul]
theorem flips_none (is : m = xorAll (between 0 r) fun d => (x d).toNat * f d) (none : x r = false) : m = xorAll (between 0 (r + 1)) fun d => (x d).toNat * f d := by
  rw [xor_next, none, is, Bool.toNat_false, Nat.zero_mul, Nat.xor_zero]

/-- The coefficients of a sum of rows are known if the sum is: the rows are in a triangular form. -/
theorem same_rows {κ : Nat → Nat} (low : ∀ d, d < D → ∀ r, r < d → a (d * m + r) = false) (on : ∀ d, d < D → a (d * m + d) = false → κ d = 0)
    (zero : ∀ r, r < D → (xorAll (between 0 D) fun d => κ d * (a (d * m + r)).toNat) = 0) : ∀ d, d < D → κ d = 0 := by
  intro d
  induction d using Nat.strongRecOn with
  | ind d ih =>
    intro hd
    cases one : a (d * m + d) with
    | false => exact on d hd one
    | true =>
      rw [← zero d hd, xorAll_congr (g := fun v => if v = d then κ d else 0) fun v l => ?_, xorAll_one (nodup_between _ _), if_pos (mem_between.2 ⟨Nat.zero_le _, hd⟩)]
      have hv := (mem_between.1 l).2
      show κ v * (a (v * m + d)).toNat = if v = d then κ d else 0
      by_cases e : v = d
      · rw [if_pos e, e, one, Bool.toNat_true, Nat.mul_one]
      · rw [if_neg e]
        rcases Nat.lt_or_gt_of_ne e with l | l
        · rw [ih v l hv, Nat.zero_mul]
        · rw [low v hv d l, Bool.toNat_false, Nat.mul_zero]

theorem xor_none {x y : Nat} (h : x ^^^ y = 0) : x = y := cancel (z := y) (by rw [h, Nat.xor_self])

/-- What is known after the last edge: the rows, the sums, and that each edge has one. -/
structure Known (B : Board) (m : Nat) (s t a k c q : Nat → Bool) (w : Nat → Nat) : Prop where
  row : ∀ d, d < B.detectors → ∀ r, r < B.detectors → (a (d * m + r)).toNat = xorAll (B.near r) fun i => (a (d * m + (B.detectors + i))).toNat
  low : ∀ d, d < B.detectors → ∀ r, r < d → a (d * m + r) = false
  rows : ∀ d, d < B.detectors → ∀ i, i < B.graph.length → a (d * m + (B.detectors + i)) = true → q i = true
  left : ∀ j, j < B.detectors → (s j).toNat = xorAll (between 0 B.detectors) fun v => (c v).toNat * (a (v * m + j)).toNat
  first : ∀ i, i < B.graph.length → (t (B.detectors + i)).toNat = xorAll (between 0 B.detectors) fun v => (c v).toNat * (a (v * m + (B.detectors + i))).toNat
  used : ∀ v, v < B.detectors → c v = true → a (v * m + v) = true
  on : ∀ i, i < B.graph.length → ∀ d, d < B.detectors → k (i * B.detectors + d) = true → a (d * m + d) = true
  light : ∀ i, i < B.graph.length → ∀ d, d < B.detectors → k (i * B.detectors + d) = true → ∀ j, j < B.graph.length → a (d * m + (B.detectors + j)) = true → w j ≤ w i
  span : ∀ i, i < B.graph.length → ∀ r, r < B.detectors → has B i r = xorAll (between 0 B.detectors) fun d => (k (i * B.detectors + d)).toNat * (a (d * m + r)).toNat
  basis : ∀ i, i < B.graph.length → q i = true → ∀ j, j < B.graph.length → (if j = i then 1 else 0) = xorAll (between 0 B.detectors) fun d => (k (i * B.detectors + d)).toNat * (a (d * m + (B.detectors + j))).toNat

theorem known (row : ∀ d, d < B.detectors → ∀ r, r < B.detectors → (a (d * m + r)).toNat = xorAll (B.near r) fun i => (a (d * m + (B.detectors + i))).toNat)
    (low : ∀ d, d < B.detectors → ∀ r, r < d → a (d * m + r) = false) (rows : ∀ d, d < B.detectors → ∀ i, i < B.graph.length → a (d * m + (B.detectors + i)) = true → q i = true)
    (left : ∀ j, j < B.detectors → (s j).toNat = (t j).toNat ^^^ xorAll (between 0 B.detectors) fun v => (c v).toNat * (a (v * m + j)).toNat)
    (first : ∀ i, i < B.graph.length → (t (B.detectors + i)).toNat = xorAll (between 0 B.detectors) fun v => (c v).toNat * (a (v * m + (B.detectors + i))).toNat)
    (used : ∀ v, v < B.detectors → c v = true → a (v * m + v) = true)
    (on : ∀ i, i < B.graph.length → ∀ d, d < B.detectors → k (i * B.detectors + d) = true → a (d * m + d) = true)
    (light : ∀ i, i < B.graph.length → ∀ d, d < B.detectors → k (i * B.detectors + d) = true → ∀ j, j < B.graph.length → a (d * m + (B.detectors + j)) = true → w j ≤ w i)
    (span : ∀ i, i < B.graph.length → done i = true → ∀ r, r < B.detectors → has B i r = xorAll (between 0 B.detectors) fun d => (k (i * B.detectors + d)).toNat * (a (d * m + r)).toNat)
    (basis : ∀ i, i < B.graph.length → q i = true → ∀ j, j < B.graph.length →
      (if j = i then 1 else 0) = xorAll (between 0 B.detectors) fun d => (k (i * B.detectors + d)).toNat * (a (d * m + (B.detectors + j))).toNat)
    (count : (sumAll (between 0 B.graph.length) fun i => (done i).toNat) = n) (le : n ≤ B.graph.length) (ge : B.graph.length ≤ n)
    (empty : ∀ r, r < p → t r = false) (full : B.detectors ≤ p) : Known B m s t a k c q w :=
  { row, low, rows, first, used, on, light, basis
    left := fun j hj => by rw [left j hj, empty j (by omega), Bool.toNat_false, Nat.zero_xor]
    span := fun i hi => span i hi (all_done (n := B.graph.length) (done := done) (by omega) i hi) }

/-- The sum of rows for the edge `i`, at the edge `j`. -/
abbrev Rows (B : Board) (m : Nat) (k a : Nat → Bool) (i j : Nat) : Nat := xorAll (between 0 B.detectors) fun d => (k (i * B.detectors + d)).toNat * (a (d * m + (B.detectors + j))).toNat

/-- **The first solution is the sum of the rows of all edges in `T`**, for each `T` with the syndrome. -/
theorem first_solution [B.Good] (is : Known B m s t a k c q w) (happened : ∀ r, r < B.detectors → (s r).toNat = xorAll (B.near r) fun i => (T i).toNat) (hj : j < B.graph.length) :
    (t (B.detectors + j)).toNat = xorAll (between 0 B.graph.length) fun i => (T i).toNat * Rows B m k a i j := by
  have same : ∀ d, d < B.detectors → (c d).toNat = xorAll (between 0 B.graph.length) fun i => (T i).toNat * (k (i * B.detectors + d)).toNat := fun d hd => by
    refine xor_none (same_rows (κ := fun d => (c d).toNat ^^^ xorAll (between 0 B.graph.length) fun i => (T i).toNat * (k (i * B.detectors + d)).toNat) is.low (fun d hd no => ?_) (fun r hr => ?_) d hd)
    · have one : c d = false := by cases h : c d with | false => rfl | true => rw [is.used d hd h] at no; cases no
      show (c d).toNat ^^^ _ = 0
      rw [one, Bool.toNat_false, Nat.zero_xor]
      refine xorAll_zero fun i l => ?_
      cases h : k (i * B.detectors + d) with
      | false => exact Nat.mul_zero _
      | true => rw [is.on i (mem_between.1 l).2 d hd h] at no; cases no
    · have split : ∀ x y z : Nat, x ≤ 1 → (y ^^^ z) * x = y * x ^^^ z * x := fun x y z h => by
        match x, h with
        | 0, _ => simp
        | 1, _ => simp
      rw [xorAll_congr fun d _ => split _ _ _ (Bool.toNat_le _), xorAll_xor, ← is.left r hr, happened r hr, ← spanned (W := m) (fun i hi _ => is.span i hi) hr, Nat.xor_self]
  rw [is.first j hj, xorAll_congr fun d l => by rw [same d (mem_between.1 l).2, sum_bit], xorAll_swap]
  exact xorAll_congr fun i _ => by rw [bit_sum]; exact xorAll_congr fun d _ => Nat.mul_assoc ..

/-- An edge outside of the basis has a silent set: itself, and the edges of its rows.  They are in the basis, and do not come later. -/
theorem silent_sets [good : B.Good] {z : Nat} (is : Known B m s t a k c q w) (keys : ∀ i, i < B.graph.length → w i = key B z i) : Silent B z fun i => !q i := by
  intro e he out
  have out : q e = false := by simpa using out
  have bit : ∀ j, (if j = e then 1 else 0) ^^^ Rows B m k a e j < 2 ^ 1 := fun j =>
    Nat.xor_lt_two_pow (by split <;> decide) (xorAll_lt fun d _ => by cases k (e * B.detectors + d) <;> cases a (d * m + (B.detectors + j)) <;> decide)
  have value : ∀ j, (decide ((if j = e then 1 else 0) ^^^ Rows B m k a e j = 1)).toNat = (if j = e then 1 else 0) ^^^ Rows B m k a e j := fun j => by
    have := bit j
    by_cases h : (if j = e then 1 else 0) ^^^ Rows B m k a e j = 1
    · rw [h]; rfl
    · rw [decide_eq_false h, Bool.toNat_false]; omega
  have some : ∀ j, j < B.graph.length → ¬Rows B m k a e j = 0 → q j = true ∧ w j ≤ w e := fun j hj h => by
    refine Classical.byContradiction fun no => h (xorAll_zero fun d l => ?_)
    have hd := (mem_between.1 l).2
    cases one : k (e * B.detectors + d) with
    | false => exact Nat.zero_mul _
    | true => cases two : a (d * m + (B.detectors + j)) with
      | false => rfl
      | true => exact absurd ⟨is.rows d hd j hj two, is.light e he d hd one j hj two⟩ no
  refine ⟨fun j => decide ((if j = e then 1 else 0) ^^^ Rows B m k a e j = 1), Nat.eq_of_testBit_eq fun d => ?_, ?_, fun j hj zj ne => ?_⟩
  · have sum := good.syndrome (fun j => decide ((if j = e then 1 else 0) ^^^ Rows B m k a e j = 1)) d
    simp only [value] at sum
    have zero : (xorAll (B.near d) fun j => (if j = e then 1 else 0) ^^^ Rows B m k a e j) = 0 := by
      by_cases hd : d < B.detectors
      · rw [xorAll_xor, near_one he, xorAll_swap, xorAll_congr (l := between 0 B.detectors) (g := fun v => (k (e * B.detectors + v)).toNat * (a (v * m + d)).toNat) fun v l =>
          (bit_sum ..).symm.trans (congrArg _ (is.row v (mem_between.1 l).2 d hd).symm), ← is.span e he d hd, Nat.xor_self]
      · exact xorAll_zero fun i l => absurd (good.ends_lt (Board.mem_near.1 l).2) hd
    rw [zero] at sum
    rw [Nat.zero_testBit]
    cases h : (B.graph.syndrome _).testBit d with
    | false => rfl
    | true => rw [h] at sum; cases sum
  · have : Rows B m k a e e = 0 := Classical.byContradiction fun h => by rw [(some e he h).1] at out; cases out
    simp [this]
  · have : ¬Rows B m k a e j = 0 := fun h => by simp [h, ne] at zj
    have ⟨h, le⟩ := some j hj this
    exact ⟨by simp [h], keys j hj ▸ keys e he ▸ le⟩

/-- **The sweep has tried `T`, if at most one edge of `T` is outside of the basis.**  So what it has kept has no more edges. -/
theorem no_more [B.Good] {least : Nat} (is : Known B m s t a k c q w) (happened : ∀ r, r < B.detectors → (s r).toNat = xorAll (B.near r) fun i => (T i).toNat)
    (first : least ≤ sumAll (between 0 B.graph.length) fun j => (t (B.detectors + j)).toNat)
    (best : ∀ i, i < B.graph.length → least ≤ sumAll (between 0 B.graph.length) (Tried B.detectors m t k a i))
    (one : ∀ a, a < B.graph.length → ∀ b, b < B.graph.length → T a = true → T b = true → (!q a) = true → (!q b) = true → a = b) : least ≤ B.graph.count T := by
  rw [count_ones]
  have at_most : ∀ g : Nat → Nat, least ≤ sumAll (between 0 B.graph.length) g → (∀ j, j < B.graph.length → g j = (T j).toNat) → least ≤ ones (between 0 B.graph.length) T :=
    fun g le same => Nat.le_trans le (Nat.le_of_eq (sumAll_in fun j _ l => same j l))
  have itself : ∀ j, j < B.graph.length → (xorAll (between 0 B.graph.length) fun i => (T i).toNat * if j = i then 1 else 0) = (T j).toNat := fun j hj => by
    rw [xorAll_congr (g := fun i => if i = j then (T j).toNat else 0) fun i _ => ?_, xorAll_one (nodup_between _ _), if_pos (mem_between.2 ⟨Nat.zero_le _, hj⟩)]
    by_cases h : i = j
    · subst h; simp
    · have : ¬j = i := fun e => h e.symm
      simp [h, this]
  by_cases some : ∃ e, e < B.graph.length ∧ T e = true ∧ q e = false
  · obtain ⟨e, he, te, qe⟩ := some
    refine at_most _ (best e he) fun j hj => ?_
    rw [Tried, first_solution is happened hj, ← itself j hj]
    have : (xorAll (between 0 B.graph.length) fun i => (T i).toNat * Rows B m k a i j) =
        (xorAll (between 0 B.graph.length) fun i => (T i).toNat * if j = i then 1 else 0) ^^^ ((if j = e then 1 else 0) ^^^ Rows B m k a e j) := by
      rw [show (if j = e then 1 else 0) ^^^ Rows B m k a e j = xorAll (between 0 B.graph.length) fun i => if i = e then (if j = e then 1 else 0) ^^^ Rows B m k a e j else 0 by
        rw [xorAll_one (nodup_between _ _), if_pos (mem_between.2 ⟨Nat.zero_le _, he⟩)], ← xorAll_xor]
      refine xorAll_congr fun i l => ?_
      have hi := (mem_between.1 l).2
      by_cases ie : i = e
      · subst ie; rw [if_pos rfl, te, Bool.toNat_true, Nat.one_mul, Nat.one_mul, ← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]
      · rw [if_neg ie, Nat.xor_zero]
        cases ti : T i with
        | false => rw [Bool.toNat_false, Nat.zero_mul, Nat.zero_mul]
        | true =>
          have : q i = true := Classical.byContradiction fun h => ie (one i hi e he ti te (by simpa using h) (by simp [qe]))
          rw [is.basis i hi this j hj]
    rw [this, Nat.xor_assoc, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
  · refine at_most _ first fun j hj => ?_
    rw [first_solution is happened hj, ← itself j hj]
    refine xorAll_congr fun i l => ?_
    have hi := (mem_between.1 l).2
    cases ti : T i with
    | false => rw [Bool.toNat_false, Nat.zero_mul, Nat.zero_mul]
    | true =>
      have : q i = true := Classical.byContradiction fun h => some ⟨i, hi, ti, by simpa using h⟩
      rw [is.basis i hi this j hj]

/-- **At the end** the correction has the syndrome, and the answer is what it flips.  Each edge outside of the basis has its silent set, and no `T` with the
syndrome has fewer edges than the correction, if at most one edge of `T` is outside. -/
theorem swept [good : B.Good] {z out least : Nat} (known : z < 2 ^ B.detectors) (same : ∀ d, d < B.detectors → s d = z.testBit d) (keys : ∀ i, i < B.graph.length → w i = key B z i)
    (is : Known B m s t a k c q w) (solves : ∀ r, r < B.detectors → (s r).toNat = xorAll (B.near r) fun i => (x i).toNat) (flips : out = xorAll (between 0 p) fun d => (x d).toNat * B.flips d)
    (le : p ≤ B.graph.length) (ge : B.graph.length ≤ p) (size : least = sumAll (between 0 B.graph.length) fun j => (x j).toNat)
    (first : least ≤ sumAll (between 0 B.graph.length) fun j => (t (B.detectors + j)).toNat)
    (best : ∀ i, i < e → least ≤ sumAll (between 0 B.graph.length) (Tried B.detectors m t k a i)) (all : B.graph.length ≤ e) :
    B.graph.syndrome x = z ∧ B.graph.observables x = out ∧ ∃ o, Silent B z o ∧ ∀ T, B.graph.syndrome T = z →
      (∀ a, a < B.graph.length → ∀ b, b < B.graph.length → T a = true → T b = true → o a = true → o b = true → a = b) → B.graph.count x ≤ B.graph.count T := by
  obtain rfl := Nat.le_antisymm le ge
  refine ⟨Nat.eq_of_testBit_eq fun r => ?_, by rw [flips_sum, flips], _, silent_sets is keys, fun T has one => ?_⟩
  · have bit := good.syndrome x r
    by_cases hr : r < B.detectors
    · rw [← solves r hr, same r hr] at bit
      revert bit
      cases (B.graph.syndrome x).testBit r <;> cases z.testBit r <;> decide
    · rw [xorAll_zero fun i l => absurd (good.ends_lt (Board.mem_near.1 l).2) hr] at bit
      rw [Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le known (Nat.pow_le_pow_right (by decide) (Nat.not_lt.1 hr)))]
      revert bit
      cases (B.graph.syndrome x).testBit r <;> decide
  · rw [show B.graph.count x = least from count_ones.trans size.symm]
    exact no_more is (bits_near same has) first (fun i hi => best i (by omega)) one

end DecoderProof.IR.Named.Sweep
