import LogicalQ.BridgeCalls
/-!
# Without errors no bit of the decoder is 1 and nothing is flipped, for every number of rounds

A comparison of results goes back through the circuit.  If only results of one round or of two rounds next to each other count, the kernel goes back through these
rounds, and `settles` says that what is left becomes 1 before them, whatever their number is.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerCore ScalerCore.Clifford

namespace Laps
variable {l : Laps} {k : ℕ}

/-- **It becomes 1**, if it goes back through any number of rounds and the first part, and no result counts. -/
def settles (l : Laps) (Q : Product) : Bool := match l.round.back [] Q with
  | some (Q', false) => decide (l.round.back [] Q' = some (Q', false) ∧ l.first.back [] Q' = some ([], false) ∧ l.first.back [] Q = some ([], false))
  | _ => false

theorem knows_from {start : SignSums} {M Mz : List ℕ} (P : ℕ → Product) {Mr : ℕ → List ℕ} {t : ℕ} (ht : t ≤ k) (late : ∀ m ∈ M, start.length ≤ m)
    (last : Window M (start.length + l.first.size + k * l.round.size) l.last.size Mz) (hz : l.last.back Mz [] = some (P k, false))
    (each : ∀ u, t ≤ u → u < k → Window M (start.length + l.first.size + u * l.round.size) l.round.size (Mr u))
    (hr : ∀ u, t ≤ u → u < k → l.round.back (Mr u) (P (u + 1)) = some (P u, false))
    (before : ∀ u < t, Window M (start.length + l.first.size + u * l.round.size) l.round.size []) (first : Window M start.length l.first.size [])
    (one : l.settles (P t) = true) : Back.knows start (allOps (l.does k)) M = true := by
  unfold settles at one
  split at one
  · rename_i Q' h
    obtain ⟨h1, h2, h3⟩ := of_decide_eq_true one
    refine knows (l := l) (k := k) (fun u => if t ≤ u then P u else Q') (Mr := fun u => if t ≤ u then Mr u else []) late last (by beta_reduce; rw [if_pos ht]; exact hz) (fun u hu => ?_) (fun u hu => ?_) first ?_
    · by_cases c : t ≤ u
      · beta_reduce; rw [if_pos c]; exact each u c hu
      · beta_reduce; rw [if_neg c]; exact before u (by omega)
    · by_cases c : t ≤ u
      · beta_reduce; rw [if_pos c, if_pos c, if_pos (by omega)]; exact hr u c hu
      · beta_reduce; rw [if_neg c, if_neg c]
        by_cases e : t ≤ u + 1
        · obtain rfl : t = u + 1 := by omega
          beta_reduce; rw [if_pos le_rfl]; exact h
        · beta_reduce; rw [if_neg e]; exact h1
    · by_cases c : t ≤ 0
      · obtain rfl : t = 0 := by omega
        beta_reduce; rw [if_pos le_rfl]; exact h3
      · beta_reduce; rw [if_neg c]; exact h2
  · cases one

/-! ## Which results are in a part -/

theorem window_here (L : List ℕ) (s b : ℕ) : Window (L.map (s + ·)) s b L := fun i _ => by
  rw [xorOf_map]; congr 1; funext m; simp
theorem window_none {M : List ℕ} {s b : ℕ} (h : ∀ m ∈ M, m < s ∨ s + b ≤ m) : Window M s b [] := fun i hi => by
  rw [xorOf_congr (r' := fun _ => false) fun m hm => by have := h m hm; simp only [beq_eq_false_iff_ne]; omega]
  clear h; induction M with
  | nil => rfl
  | cons a M ih => exact (Bool.false_xor _).trans ih
theorem window_append {M M' : List ℕ} {s b : ℕ} {L L' : List ℕ} (h : Window M s b L) (h' : Window M' s b L') : Window (M ++ M') s b (L ++ L') := fun i hi => by
  rw [xorOf_append, xorOf_append, h i hi, h' i hi]

/-! ## The comparisons of a memory -/

/-- Something is left, and it becomes 1. -/
def toOne (l : Laps) : Option (Product × Bool) → Bool
  | some (Q, false) => l.settles Q
  | _ => false
theorem toOne_some {r : Option (Product × Bool)} (h : l.toOne r = true) : ∃ Q, r = some (Q, false) ∧ l.settles Q = true := by
  match r, h with
  | some (Q, false), h => exact ⟨Q, rfl, h⟩
/-- `P` and then these results once more, one round before -/
def again (l : Laps) (m : ℕ) : Option (Product × Bool) → Option (Product × Bool)
  | some (Q, false) => l.round.back [m] Q
  | _ => none
theorem again_some {m : ℕ} {r : Option (Product × Bool)} {x : Product × Bool} (h : l.again m r = some x) : ∃ Q, r = some (Q, false) ∧ l.round.back [m] Q = some x := by
  match r, h with
  | some (Q, false), h => exact ⟨Q, rfl, h⟩

/-- **What the kernel checks for a check**: `m` is the number of its result in a round, and `ds` are those of its data qubits at the end. -/
def calm (l : Laps) (m : ℕ) (ds : List ℕ) : Bool :=
  l.toOne (l.last.back (m :: ds) []) && (l.toOne (l.last.back [m] []) && (l.toOne (l.round.back [m] []) &&
    (l.toOne (l.again m (l.last.back [m] [])) && l.toOne (l.again m (l.round.back [m] [])))))

variable {start : SignSums}

/-- Only results of the last part count. -/
theorem knows_last {L : List ℕ} (one : l.toOne (l.last.back L []) = true) : Back.knows start (allOps (l.does k)) (L.map (start.length + l.first.size + k * l.round.size + ·)) = true := by
  obtain ⟨Q, hQ, one⟩ := toOne_some one
  refine knows_from (fun _ => Q) le_rfl (fun m hm => ?_) (window_here _ _ _) hQ (Mr := fun _ => []) (fun u h h' => absurd h' (by omega)) (fun u h h' => absurd h' (by omega)) (fun u hu => window_none fun m hm => ?_)
    (window_none fun m hm => ?_) one
  · obtain ⟨x, -, rfl⟩ := List.mem_map.1 hm; omega
  · obtain ⟨x, -, rfl⟩ := List.mem_map.1 hm
    have : (u + 1) * l.round.size ≤ k * l.round.size := Nat.mul_le_mul_right _ hu
    rw [Nat.succ_mul] at this; omega
  · obtain ⟨x, -, rfl⟩ := List.mem_map.1 hm; omega

/-- Nothing is compared after round `t`, and `1` stays `1`. -/
theorem rest_one (plain : l.round.ops.all plain = true ∧ l.last.ops.all LogicalQ.Noise.plain = true) : l.last.back [] [] = some ([], false) ∧ l.round.back [] [] = some ([], false) :=
  ⟨Back.backFrom_none plain.2 _, Back.backFrom_none plain.1 _⟩

/-- Only a result of round `t` counts. -/
theorem knows_round (plain : l.round.ops.all plain = true ∧ l.last.ops.all LogicalQ.Noise.plain = true) {m t : ℕ} (hm : m < l.round.size) (ht : t < k) (one : l.toOne (l.round.back [m] []) = true) :
    Back.knows start (allOps (l.does k)) [start.length + l.first.size + t * l.round.size + m] = true := by
  obtain ⟨Q, hQ, one⟩ := toOne_some one
  obtain ⟨r1, r2⟩ := rest_one plain
  have far : ∀ u, u ≠ t → Window [start.length + l.first.size + t * l.round.size + m] (start.length + l.first.size + u * l.round.size) l.round.size [] := fun u hu => window_none fun x hx => by
    obtain rfl := List.mem_singleton.1 hx
    rcases Nat.lt_or_gt_of_ne hu with h | h
    · have : (u + 1) * l.round.size ≤ t * l.round.size := Nat.mul_le_mul_right _ h
      rw [Nat.succ_mul] at this; omega
    · have : (t + 1) * l.round.size ≤ u * l.round.size := Nat.mul_le_mul_right _ h
      rw [Nat.succ_mul] at this; omega
  refine knows_from (fun u => if u = t then Q else []) (Nat.le_of_lt ht) (fun x hx => by obtain rfl := List.mem_singleton.1 hx; omega) (Mz := []) (window_none fun x hx => ?_) (by beta_reduce; rw [if_neg (by omega)]; exact r1)
    (Mr := fun u => if u = t then [m] else []) (fun u h h' => ?_) (fun u h h' => ?_) (fun u hu => far u (by omega)) (window_none fun x hx => ?_) (by simpa using one)
  · obtain rfl := List.mem_singleton.1 hx
    have : (t + 1) * l.round.size ≤ k * l.round.size := Nat.mul_le_mul_right _ ht
    rw [Nat.succ_mul] at this; omega
  · by_cases e : u = t
    · subst e; beta_reduce; rw [if_pos rfl]; exact window_here [m] _ _
    · beta_reduce; rw [if_neg e]; exact far u e
  · by_cases e : u = t
    · subst e; beta_reduce; rw [if_pos rfl, if_pos rfl, if_neg (by omega)]; exact hQ
    · beta_reduce; rw [if_neg e, if_neg e, if_neg (by omega)]; exact r2
  · obtain rfl := List.mem_singleton.1 hx; omega

/-- The same result in round `t` and in the next one, or in the last part -/
theorem knows_two (plain : l.round.ops.all plain = true ∧ l.last.ops.all LogicalQ.Noise.plain = true) {m t : ℕ} (hm : m < l.round.size) (small : l.round.size ≤ l.last.size) (ht : t < k)
    (one : l.toOne (l.again m (l.last.back [m] [])) = true) (one' : l.toOne (l.again m (l.round.back [m] [])) = true) :
    Back.knows start (allOps (l.does k)) [start.length + l.first.size + t * l.round.size + m, start.length + l.first.size + (t + 1) * l.round.size + m] = true := by
  obtain ⟨r1, r2⟩ := rest_one plain
  have apart : ∀ u v, u < v → u * l.round.size + l.round.size ≤ v * l.round.size := fun u v h => by
    have : (u + 1) * l.round.size ≤ v * l.round.size := Nat.mul_le_mul_right _ h
    rwa [Nat.succ_mul] at this
  have far : ∀ (u v b : ℕ), (u < v ∨ v < u ∧ b = l.round.size) → Window [start.length + l.first.size + u * l.round.size + m] (start.length + l.first.size + v * l.round.size) b [] := fun u v b h =>
    window_none fun x hx => by
      obtain rfl := List.mem_singleton.1 hx
      rcases h with h | ⟨h, rfl⟩
      · have := apart u v h; omega
      · have := apart v u h; omega
  have here : ∀ (u b : ℕ), Window [start.length + l.first.size + u * l.round.size + m] (start.length + l.first.size + u * l.round.size) b [m] := fun u b => window_here [m] _ _
  have both : ∀ (x y : ℕ), [x, y] = [x] ++ [y] := fun _ _ => rfl
  have late : ∀ x ∈ [start.length + l.first.size + t * l.round.size + m, start.length + l.first.size + (t + 1) * l.round.size + m], start.length ≤ x := fun x hx => by
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hx; omega
  have start' : Window [start.length + l.first.size + t * l.round.size + m, start.length + l.first.size + (t + 1) * l.round.size + m] start.length l.first.size [] := window_none fun x hx => by
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hx; omega
  rcases Nat.lt_or_ge (t + 1) k with more | last
  · obtain ⟨Q, hQ, settled⟩ := toOne_some one'
    obtain ⟨R, hR, hQ⟩ := again_some hQ
    refine knows_from (fun u => if u = t then Q else if u = t + 1 then R else []) (Nat.le_of_lt ht) late (Mz := []) ?_ (by beta_reduce; rw [if_neg (by omega), if_neg (by omega)]; exact r1)
      (Mr := fun u => if u = t then [m] else if u = t + 1 then [m] else []) (fun u h h' => ?_) (fun u h h' => ?_) (fun u hu => ?_) start' (by simpa using settled)
    · rw [both]; exact window_append (far _ _ _ (.inl ht)) (far _ _ _ (.inl more))
    · rw [both]
      by_cases e : u = t
      · subst e; beta_reduce; rw [if_pos rfl]; exact window_append (here _ _) (far _ _ _ (.inr ⟨by omega, rfl⟩))
      · beta_reduce; rw [if_neg e]
        by_cases e' : u = t + 1
        · subst e'; beta_reduce; rw [if_pos rfl]; exact window_append (far _ _ _ (.inl (by omega))) (here _ _)
        · beta_reduce; rw [if_neg e']; exact window_append (far _ _ _ (.inl (by omega))) (far _ _ _ (.inl (by omega)))
    · by_cases e : u = t
      · subst e; beta_reduce; rw [if_pos rfl, if_pos rfl, if_neg (by omega), if_pos rfl]; exact hQ
      · beta_reduce; rw [if_neg e, if_neg e, if_neg (show ¬ u + 1 = t by omega), if_neg (show ¬ u + 1 = t + 1 by omega)]
        by_cases e' : u = t + 1
        · subst e'; beta_reduce; rw [if_pos rfl, if_pos rfl]; exact hR
        · beta_reduce; rw [if_neg e', if_neg e']; exact r2
    · rw [both]; exact window_append (far _ _ _ (.inr ⟨hu, rfl⟩)) (far _ _ _ (.inr ⟨by omega, rfl⟩))
  · obtain rfl : k = t + 1 := by omega
    obtain ⟨Q, hQ, settled⟩ := toOne_some one
    obtain ⟨R, hR, hQ⟩ := again_some hQ
    refine knows_from (fun u => if u = t then Q else R) (Nat.le_of_lt ht) late (Mz := [m]) ?_ (by beta_reduce; rw [if_neg (by omega)]; exact hR)
      (Mr := fun _ => [m]) (fun u h h' => ?_) (fun u h h' => ?_) (fun u hu => ?_) start' (by simpa using settled)
    · rw [both]; exact window_append (far _ _ _ (.inl ht)) (here _ _)
    · obtain rfl : u = t := by omega
      rw [both]; exact window_append (here _ _) (far _ _ _ (.inr ⟨by omega, rfl⟩))
    · obtain rfl : u = t := by omega
      beta_reduce; rw [if_pos rfl, if_neg (by omega)]; exact hQ
    · rw [both]; exact window_append (far _ _ _ (.inr ⟨hu, rfl⟩)) (far _ _ _ (.inr ⟨by omega, rfl⟩))
end Laps
end LogicalQ.Noise
