import DecoderProof.Grown
import DecoderProof.GraphSums
/-!
# A matching graph as a net

In a matching graph each edge has at most two ends (`Board.Pairs`).  With the boundary as a node of its own it has two.  Then syndrome,
observables and weight are those of the net (`sees_bit`, `observables_bit`, `weight_length`).
-/
namespace DecoderProof

/-- A sum that starts with its first term. -/
theorem tot_front {n : Nat} {f : Nat → Nat} : tot (n + 1) f = f 0 + tot n fun i => f (i + 1) := by
  induction n with
  | zero => rfl
  | succ n ih => rw [tot, ih, tot]; omega

theorem Graph.weight_tot (G : Graph) (x : Choice) : G.weight x = tot G.length fun e => if x e then (G[e]?.map Edge.w).getD 0 else 0 := by
  induction G generalizing x with
  | nil => rfl
  | cons g G ih => rw [Graph.weight, ih, List.length_cons, tot_front]; rfl

namespace IR.Named

theorem xorAll_append {l l' : List Nat} {f : Nat → Nat} : xorAll (l ++ l') f = xorAll l f ^^^ xorAll l' f := by
  induction l with
  | nil => exact (Nat.zero_xor _).symm
  | cons d l ih => rw [List.cons_append, xorAll_cons, ih, xorAll_cons, Nat.xor_assoc]

theorem xorAll_range {n : Nat} {f : Nat → Nat} : xorAll (List.range (n + 1)) f = f n ^^^ xorAll (List.range n) f := by
  rw [List.range_succ, xorAll_append, xorAll_cons, xorAll_nil, Nat.xor_zero, Nat.xor_comm]

/-- A sum of bits is their parity. -/
theorem xorAll_par {n : Nat} {f : Nat → Bool} : xorAll (List.range n) (fun e => (f e).toNat) = (par n f).toNat := by
  induction n with
  | zero => rfl
  | succ n ih => rw [xorAll_range, ih, par]; cases f n <;> cases par n f <;> rfl

theorem xorAll_testBit {n i : Nat} {f : Nat → Nat} : (xorAll (List.range n) f).testBit i = par n fun e => (f e).testBit i := by
  induction n with
  | zero => exact Nat.zero_testBit i
  | succ n ih => rw [xorAll_range, Nat.testBit_xor, ih, par]

namespace Board
variable {B : Board}

/-- The graph is one for matching: no edge has more than two ends. -/
def Pairs (B : Board) : Prop := ∀ e, (B.ends e).length ≤ 2

/-- The first end of an edge, or the boundary. -/
def one (B : Board) (e : Nat) : Nat := match B.ends e with | [a, _] => a | _ => B.detectors
/-- The last end of an edge, or the boundary. -/
def two (B : Board) (e : Nat) : Nat := match B.ends e with | [a] | [_, a] => a | _ => B.detectors

theorem Good.one_le (good : B.Good) (e : Nat) : B.one e ≤ B.detectors := by
  unfold one; split
  · exact Nat.le_of_lt (good.ends_lt (e := e) (by simp [*]))
  · exact Nat.le_refl _
theorem Good.two_le (good : B.Good) (e : Nat) : B.two e ≤ B.detectors := by
  unfold two; split
  · exact Nat.le_of_lt (good.ends_lt (e := e) (by simp [*]))
  · exact Nat.le_of_lt (good.ends_lt (e := e) (by simp [*]))
  · exact Nat.le_refl _

/-- The graph as a net. -/
def net (B : Board) [good : B.Good] : Net := ⟨B.graph.length, B.detectors, B.one, B.two, fun e _ => good.one_le e, fun e _ => good.two_le e⟩

variable [good : B.Good]

/-- The ends of an edge are the two nodes, apart from the boundary. -/
theorem Pairs.ends (pairs : B.Pairs) {e v : Nat} (hv : v < B.detectors) :
    (B.ends e).contains v = (decide (B.one e = v) ^^ decide (B.two e = v)) := by
  have few := pairs e
  have once := good.nodup_ends e
  have o : B.one e = match B.ends e with | [a, _] => a | _ => B.detectors := rfl
  have t : B.two e = match B.ends e with | [a] | [_, a] => a | _ => B.detectors := rfl
  revert few once o t
  rcases B.ends e with _ | ⟨a, _ | ⟨b, _ | _⟩⟩ <;> intro few once o t <;> simp only [List.length] at few
  · simp [o, t]
  · simp [o, t, Nat.ne_of_gt hv, eq_comm (a := v)]
  · have ne : a ≠ b := by simp at once; exact once
    simp only [o, t]
    by_cases p : a = v
    · subst p; simp [ne.symm]
    · by_cases q : b = v
      · subst q; simp [ne]
      · simp [p, q, Ne.symm p, Ne.symm q]
  · omega

/-- A bit of the syndrome. -/
theorem Pairs.sees_bit (pairs : B.Pairs) {x : Choice} {v : Nat} (hv : v < B.detectors) : (B.graph.syndrome x).testBit v = B.net.sees x v := by
  have := syndrome_sum (v := v) B.graph x good.once
  rw [show (fun e => (x e && ((B.graph[e]?.map Edge.D).getD []).contains v).toNat) = fun e => (x e && (B.ends e).contains v).toNat from rfl,
    xorAll_par, par_congr fun e _ => by rw [pairs.ends hv]] at this
  revert this
  show Bool.toNat _ = Bool.toNat (B.net.sees x v) → _
  cases (B.graph.syndrome x).testBit v <;> cases B.net.sees x v <;> decide

omit good in
/-- A bit of the observables. -/
theorem observables_bit {x : Choice} {i : Nat} : (B.graph.observables x).testBit i = par B.graph.length fun e => x e && (B.flips e).testBit i := by
  rw [observables_sum, xorAll_testBit]
  refine par_congr fun e _ => ?_
  show ((x e).toNat * B.flips e).testBit i = _
  cases x e <;> simp

theorem weight_length {x : Choice} : B.graph.weight x = B.net.length B.weight x := Graph.weight_tot _ _

end Board
end IR.Named
end DecoderProof
