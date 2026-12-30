import LogicalQ.BridgeCalls
/-!
# The time steps say all about the operations

`Like` compares the operations of a part of the circuit with those of the program twice: all of them together, and time step by time step, and each time qubit by qubit.  The
second one is enough (`Like.of_time`) if no operation is in a line `TICK`.  And if both have their operations in the same order, one walk through the two lists is enough
(`Like.of_lists`).  For large distances this needs much less time and memory.
-/
set_option linter.dupNamespace false
namespace LogicalQ
open ScalerCore.Clifford (Op)
open Noise (Line Step allOps)
variable {n : ℕ}

theorem sameOp_symm {a b : Op} (h : sameOp a b = true) : sameOp b a = true := by
  cases a <;> cases b <;> simp_all [sameOp]

theorem sameList_symm {a b : List Op} (h : sameList a b = true) : sameList b a = true := by
  simp only [sameList, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h ⊢
  obtain ⟨len, all⟩ := h
  refine ⟨len.symm, fun x hx => sameOp_symm (all (x.2, x.1) ?_)⟩
  rw [← List.zip_swap] at hx
  obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
  exact hy

theorem sameOps_symm {a b : List Op} (h : sameOps n a b = true) : sameOps n b a = true := by
  simp only [sameOps, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h ⊢
  obtain ⟨⟨⟨l, m⟩, i⟩, q⟩ := h
  exact ⟨⟨⟨l.symm, sameList_symm m⟩, fun o ho => i o (List.mem_append.2 (List.mem_append.1 ho).symm)⟩, fun x hx => sameList_symm (q x hx)⟩

theorem sameOps_flatten : ∀ {a b : List (List Op)}, a.length = b.length → (∀ x ∈ a.zip b, sameOps n x.1 x.2 = true) → sameOps n a.flatten b.flatten = true
  | [], [], _, _ => by simp [sameOps, sameList]
  | x :: a, y :: b, len, all => by
    rw [List.flatten_cons, List.flatten_cons]
    exact sameOps_append (all (x, y) (List.mem_cons_self ..)) (sameOps_flatten (Nat.succ.inj len) fun z hz => all z (List.mem_cons_of_mem _ hz))

theorem sameOp_eq {a b : Op} (h : sameOp a b = true) : a = b ∧ sameOp a a = true := by
  cases a <;> cases b <;> simp_all [sameOp]

theorem sameList_eq : ∀ {a b : List Op}, sameList a b = true → a = b ∧ ∀ o ∈ a, sameOp o o = true
  | [], [], _ => ⟨rfl, by simp⟩
  | [], _ :: _, h => by simp [sameList] at h
  | _ :: _, [], h => by simp [sameList] at h
  | x :: a, y :: b, h => by
    simp only [sameList, List.length_cons, List.zip_cons_cons, List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨len, one, more⟩ := h
    obtain ⟨rfl, own⟩ := sameOp_eq one
    obtain ⟨rfl, all⟩ := sameList_eq (a := a) (b := b) (by simp only [sameList, Bool.and_eq_true, decide_eq_true_eq]; exact ⟨Nat.succ.inj len, more⟩)
    exact ⟨rfl, fun o ho => by rcases List.mem_cons.1 ho with rfl | ho; exacts [own, all o ho]⟩

theorem sameList_self : ∀ {a : List Op}, (∀ o ∈ a, sameOp o o = true) → sameList a a = true
  | [], _ => rfl
  | x :: a, h => by
    have := sameList_self (a := a) fun o ho => h o (List.mem_cons_of_mem _ ho)
    simp only [sameList, List.length_cons, List.zip_cons_cons, List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at this ⊢
    exact ⟨trivial, h x (List.mem_cons_self ..), this.2⟩

/-- **The same list has the same operations on every qubit.** -/
theorem sameOps_of_list {a b : List Op} (h : sameList a b = true) (inside : (a.all fun o => (qubitsOf o).all (· < n)) = true) : sameOps n a b = true := by
  obtain ⟨rfl, own⟩ := sameList_eq h
  have part (p : Op → Bool) : sameList (a.filter p) (a.filter p) = true := sameList_self fun o ho => own o (List.mem_filter.1 ho).1
  simp only [sameOps, Bool.and_eq_true, decide_eq_true_eq, List.all_append, List.all_eq_true (l := List.range n)]
  exact ⟨⟨⟨trivial, part _⟩, inside, inside⟩, fun q _ => part _⟩

namespace Experiment

/-- No line `TICK` has an operation. -/
def onlyTicks (c : List (Line × Step)) : Bool := c.all fun x => match x.1 with
  | .tick => (allOps [x.2]).isEmpty
  | _ => true

theorem inTime_flatten : ∀ {c : List (Line × Step)}, onlyTicks c = true → (inTime c).flatten = allOps (c.map (·.2))
  | [], _ => rfl
  | (l, s) :: c, h => by
    simp only [onlyTicks, List.all_cons, Bool.and_eq_true] at h
    obtain ⟨own, rest⟩ := h
    have more := inTime_flatten (c := c) rest
    have cut : allOps (((l, s) :: c).map (·.2)) = allOps [s] ++ allOps (c.map (·.2)) := by simp [allOps]
    rw [cut]
    by_cases tick : l = .tick
    · subst tick
      rw [show allOps [s] = [] from List.isEmpty_iff.1 own, inTime, List.flatten_cons, more]
    · have step : inTime ((l, s) :: c) = match inTime c with | [] => [] | o :: l => (allOps [s] ++ o) :: l := by cases l <;> first | rfl | exact absurd rfl tick
      rw [step, ← more]
      cases hc : inTime c with
      | nil => exact absurd hc (inTime_ne c)
      | cons o r => simp

/-- **The time steps are enough.** -/
theorem Like.of_time {ops : List (List Op)} {c : List Line} {s : List Step} (time : sameTime (n := n) [⟨ops.map joined, none, none⟩] (c.zip s) = true)
    (rest : (plain c && decide (c.length = s.length) && onlyTicks (c.zip s)) = true) : Like n ops c s := by
  simp only [Bool.and_eq_true, decide_eq_true_eq] at rest
  obtain ⟨⟨noMark, len⟩, ticks⟩ := rest
  refine ⟨?_, noMark, time, len⟩
  have all := inTime_flatten ticks
  rw [List.map_snd_zip (by omega)] at all
  rw [← all]
  simp only [sameTime, List.flatMap_cons, List.flatMap_nil, List.append_nil, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at time
  have := sameOps_symm (sameOps_flatten time.1 time.2)
  rwa [List.flatten_append, List.flatten_singleton, List.append_nil] at this

/-- In each time step, both have the same list. -/
def sameLists (n : ℕ) (ops : List (List Op)) (c : List Line) (s : List Step) : Bool :=
  let (own, steps) := (inTime (c.zip s), ops.map joined ++ [[]])
  (decide (own.length = steps.length) && (own.zip steps).all fun x => sameList x.1 x.2 && x.1.all fun o => (qubitsOf o).all (· < n)) &&
    (plain c && decide (c.length = s.length) && onlyTicks (c.zip s))

/-- **One walk through both lists is enough.** -/
theorem Like.of_lists {ops : List (List Op)} {c : List Line} {s : List Step} (h : sameLists n ops c s = true) : Like n ops c s := by
  simp only [sameLists, Bool.and_eq_true (_ && _) (_ && _)] at h
  refine Like.of_time ?_ h.2
  have h := h.1
  simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true (l := List.zip _ _)] at h
  simp only [sameTime, List.flatMap_cons, List.flatMap_nil, List.append_nil, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true (l := List.zip _ _)]
  exact ⟨h.1, fun x hx => sameOps_of_list (h.2 x hx).1 (h.2 x hx).2⟩

end Experiment
end LogicalQ
