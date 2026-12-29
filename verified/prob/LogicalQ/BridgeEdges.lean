import LogicalQ.BridgeSaid
import LogicalQ.BridgeFlips
/-!
# The edges are what single errors flip, for every number of rounds

The theorem about a memory is for a decoder that knows a graph (`Every.graph`), and people read that its edges are what single errors flip.  `Every.edges_are` proves this for the
program itself, with its own noise and its own order of the checks, and for every number of rounds: each error of the noise flips an edge or nothing, and each edge is flipped by an
error.
-/
set_option linter.dupNamespace false
namespace LogicalQ
open Noise
open LerProof (parities)
open DecoderProof (pick Choice Graph Edge)
variable {n : ℕ}

/-! ## The same errors, for all rounds together -/

/-- **The program follows the circuit of LerProof**, as in `Matches.expect`: the same errors flip the same bits. -/
theorem Noise.Matches.follows {l : Laps} {names : Terms} {d m α β : ℕ} {w : ReadsAs} {qubits results : List ℕ} (h : Matches l names d w qubits results) (ok : l.can names 15 m α β = true)
    {A : Asked} {s k : ℕ} (bits : A.bits = w.bits s k) (parts : A.parts.map (·.results) = [w.value s k]) (a b : ℕ) :
    Follows qubits.length (Same.named qubits) (A.circuit names 15 (unroll (l.circuit k)) (l.does k) s a (b * 15)).turns (LerProof.memory d (k + 1) a b).turns
      ((Noise.asOps names 15 (unroll (l.circuit k)) (l.does k) s).map (scaled a)) (LerProof.memory d (k + 1) a b).ops := by
  obtain ⟨nodup, len, le, lt, -⟩ := of_decide_eq_true h.reading
  have turns : ∀ t ≤ k, ∀ j, (j < w.b ∨ (t = k ∧ j < l.last.size)) → (A.circuit names 15 (unroll (l.circuit k)) (l.does k) s a (b * 15)).turns (s + t * w.b + j) =
      (LerProof.memory d (k + 1) a b).turns (t * Surface.lap d + Same.named results j) := by
    intro t ht j hj
    have hj' : j < results.length := by omega
    show parities _ (A.bits ++ A.parts.map (·.results)) = parities _ _
    rw [bits, parts]
    refine ReadsAs.seen_same h.reading (fun u hu i hi => ?_) a b
    have hi' : i < results.length := by omega
    refine decide_eq_decide.2 ⟨fun e => ?_, fun e => ?_⟩
    · have : u = t ∧ i = j := by
        rcases Nat.lt_trichotomy u t with h | h | h
        · have : (u + 1) * w.b ≤ t * w.b := Nat.mul_le_mul_right _ h
          rw [Nat.succ_mul] at this; omega
        · subst h; exact ⟨rfl, by omega⟩
        · have : (t + 1) * w.b ≤ u * w.b := Nat.mul_le_mul_right _ h
          rw [Nat.succ_mul] at this; omega
      rw [this.1, this.2]
    · have named_lt : ∀ i < results.length, Same.named results i < Surface.lap d := fun i hi => by
        unfold Same.named; rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi]; exact lt _ (List.getElem_mem hi)
      have h1 := named_lt i hi'
      have h2 := named_lt j hj'
      have : u = t := by
        rcases Nat.lt_trichotomy u t with h | h | h
        · have : (u + 1) * Surface.lap d ≤ t * Surface.lap d := Nat.mul_le_mul_right _ h
          rw [Nat.succ_mul] at this; omega
        · exact h
        · have : (t + 1) * Surface.lap d ≤ u * Surface.lap d := Nat.mul_le_mul_right _ h
          rw [Nat.succ_mul] at this; omega
      subst this
      rw [Same.named_inj nodup i hi' j hj' (by omega)]
  rw [Surface.memory_ops, Laps.asOps ok, h.sizes.1, h.sizes.2]
  refine Follows.scaled ?_ a
  refine .append ?_ (.append ?_ ?_)
  · have := h.first.later (R := (A.circuit names 15 (unroll (l.circuit k)) (l.does k) s a (b * 15)).turns) (R' := (LerProof.memory d (k + 1) a b).turns) (i := s) (j := 0) fun x hx => absurd hx (Nat.not_lt_zero x)
    have id : movedBy 0 (Surface.first d) = Surface.first d := by
      have e : (fun x => 0 + x) = (_root_.id : ℕ → ℕ) := funext fun x => Nat.zero_add x
      rw [movedBy, e]; exact Noise.renamed_id _
    rwa [id] at this
  · have : ∀ j ≤ k, Follows qubits.length (Same.named qubits) (A.circuit names 15 (unroll (l.circuit k)) (l.does k) s a (b * 15)).turns (LerProof.memory d (k + 1) a b).turns
        ((List.range j).flatMap fun t => movedBy (s + 0 + t * w.b) (l.round.asOps names 15)) ((List.range j).flatMap fun t => movedBy (t * Surface.lap d) (Surface.round d)) := by
      intro j
      induction j with
      | zero => exact fun _ => .nil
      | succ j ih =>
        intro hj
        simp only [List.range_succ, List.flatMap_append, List.flatMap_cons, List.flatMap_nil, List.append_nil]
        exact (ih (by omega)).append (h.round.later fun x hx => turns j (by omega) x (.inl hx))
    exact this k le_rfl
  · exact h.last.later fun x hx => turns k le_rfl x (.inr ⟨rfl, hx⟩)

/-! ## What single errors flip -/

namespace Flips
theorem flips_perm {W W' : Noise.Shares} (h : W.Perm W') (v : ℕ) : v ∈ (⟨fun _ => 0, fun _ => 0, W⟩ : Below).flips ↔ v ∈ (⟨fun _ => 0, fun _ => 0, W'⟩ : Below).flips := by
  simp only [Below.flips, List.mem_flatMap, h.mem_iff]

theorem flips_moved (φ : ℕ → ℕ) (t : Below) : (t.moved φ).flips = t.flips.map φ := by
  simp only [Below.flips, Below.moved, List.map_flatMap, List.flatMap_map, List.map_map, Function.comp_def]

theorem scaled_one (ops : List LerProof.Op) : ops.map (scaled 1) = ops := by
  refine (List.map_congr_left fun op _ => ?_).trans (List.map_id _)
  cases op with
  | noise l => simp only [scaled, Nat.one_mul, List.map_id', id]
  | _ => rfl

/-- The numbers of a table are what the single errors of the circuit flip. -/
theorem table_flips {A : Asked} {start : Noise.Start} {given : List (List ScalerCore.Clifford.Op)} {circuit : List Noise.Noisy} {T : List Noise.Fault} {c : List Noise.Step} {names : Terms} {L m α β : ℕ}
    (hc : Noise.steps given (Noise.clean circuit) = some c) (table : A.table n start given circuit [] = some T) (ok : Noise.can names L m α β circuit c = true)
    (range : 0 < L ∧ 0 < β ∧ m * α ≤ β * L) (a den : ℕ) :
    (Below.all (A.circuit names L circuit c start.length a den).turns (Noise.asOps names L circuit c start.length) {}).flips = T.flatMap fun f => f.sets.map (·.1) := by
  have shares := Asked.shares hc table ok range
  unfold Noise.sharesOf at shares
  split_ifs at shares
  obtain ⟨W, hW, e⟩ := Option.map_eq_some_iff.1 shares
  have sets := Noise.weights_sets hW
  show (Below.all (A.circuit names L circuit c start.length 1 L).turns (Noise.asOps names L circuit c start.length) {}).flips = _
  rw [Below.flips, ← e, List.flatMap_map, List.flatMap_def, List.flatMap_def, ← sets]

theorem pick_one : ∀ (l : List ℕ) (i : ℕ) (h : i < l.length), DecoderProof.pick l (fun j => j == i) = l[i]
  | a :: l, 0, _ => by
    have : (fun j : ℕ => (j + 1 == 0)) = DecoderProof.quiet := funext fun j => by simp [DecoderProof.quiet]
    rw [DecoderProof.pick, this, DecoderProof.pick_quiet]; simp
  | a :: l, i + 1, h => by
    have : (fun j : ℕ => (j + 1 == i + 1)) = fun j => j == i := funext fun j => by simp
    rw [DecoderProof.pick, this, pick_one l i (Nat.lt_of_succ_lt_succ h)]; simp

/-- **The numbers of the steps are the numbers of the edges**: first the detectors, and then the observable. -/
theorem mem_signs {d r : ℕ} (odd : d % 2 = 1) (hd : 2 ≤ d) (W : LerProof.Memory.Weights) (v : ℕ) :
    v ∈ LerProof.Memory.signs d r ↔ ∃ e ∈ (LerProof.Memory.heavy W d r).graph, v = e.dets + 2 ^ (LerProof.Memory.net d r).n * e.obs := by
  have length : (LerProof.Memory.net d r).graph.length = (LerProof.Memory.signs d r).length := by simp [LerProof.Net.graph, LerProof.Memory.net, LerProof.Memory.signs]
  have each (i : ℕ) (h : i < (LerProof.Memory.signs d r).length) : (LerProof.Memory.signs d r)[i] =
      (LerProof.Memory.net d r).graph[i].dets + 2 ^ (LerProof.Memory.net d r).n * (LerProof.Memory.net d r).graph[i].obs := by
    have := LerProof.Memory.pick_signs (r := r) odd hd fun j => j == i
    rw [pick_one _ i h, Graph.syndrome_eq, Graph.observables_eq, pick_one _ i (by rw [List.length_map]; omega), pick_one _ i (by rw [List.length_map]; omega), List.getElem_map, List.getElem_map, Nat.add_comm] at this
    exact this
  have same (e : Edge → ℕ) (he : ∀ a b : Edge, a.D = b.D → a.L = b.L → e a = e b) : (LerProof.Memory.heavy W d r).graph.map e = (LerProof.Memory.net d r).graph.map e := by
    unfold LerProof.Net.graph
    rw [List.map_map, List.map_map]
    exact List.map_congr_left fun i _ => he _ _ rfl rfl
  have all : LerProof.Memory.signs d r = (LerProof.Memory.net d r).graph.map fun e => e.dets + 2 ^ (LerProof.Memory.net d r).n * e.obs :=
    List.ext_getElem (by rw [List.length_map, length]) fun i h _ => by rw [each i h, List.getElem_map]
  rw [all, ← same _ fun a b h h' => by rw [Edge.dets, Edge.obs, h, h']; rfl, List.mem_map]
  exact exists_congr fun e => and_congr_right fun _ => eq_comm

/-- Two different places have different numbers, so no step flips nothing. -/
theorem sign_ne {d r : ℕ} (odd : d % 2 = 1) (hd : 2 ≤ d) : 0 ∉ LerProof.Memory.signs d r := fun h => by
  obtain ⟨e, he, zero⟩ := List.mem_map.1 h
  have same : LerProof.Memory.code d r e.1 = LerProof.Memory.code d r e.2 := by
    have := congrArg (· ^^^ LerProof.Memory.code d r e.2) zero
    simpa [Nat.xor_assoc] using this
  obtain ⟨h₁, h₂, h₃, h₄, -⟩ := LerProof.Memory.step_ends odd he
  have ne : e.1 ≠ e.2 := by
    obtain ⟨δ, hδ, h, _⟩ := (LerProof.Memory.mem_steps odd).1 he
    intro same
    rw [h] at same
    simp only [LerProof.Memory.shift] at same
    have h1 := congrArg (·.1) same
    have h2 := congrArg (·.2.1) same
    have h3 := congrArg (·.2.2) same
    simp only at h1 h2 h3
    simp only [LerProof.Memory.kinds, List.mem_cons, List.not_mem_nil, or_false] at hδ
    rcases hδ with rfl | rfl | rfl | rfl | rfl | rfl <;> simp only at h1 h2 h3 <;> omega
  have lt {P : LerProof.Point} (hP : P ∈ LerProof.Memory.places d r) := List.idxOf_lt_length_iff.2 hP
  simp only [LerProof.Memory.code] at same
  rcases h₁ with ⟨h, h'⟩ | ⟨h, mem⟩
  · rcases h₃ with ⟨h₃, -⟩ | ⟨h₃, mem'⟩
    · omega
    · rw [if_pos h, if_neg (by omega), if_neg (by omega)] at same
      have := Nat.pow_right_injective le_rfl same
      have := lt mem'; omega
  · rw [if_neg (by omega), if_neg (by omega), if_neg (by omega)] at same
    rcases h₃ with ⟨h₃, -⟩ | ⟨h₃, mem'⟩
    · rw [if_pos (by omega)] at same
      exact absurd same (Nat.two_pow_pos _).ne'
    · rw [if_neg (by omega)] at same
      have := Nat.pow_right_injective le_rfl same
      have a := List.getElem_idxOf (lt mem)
      have b := List.getElem_idxOf (lt mem')
      simp only [this] at a
      exact ne (a.symm.trans b)

/-- **Each edge has one or two ends.** -/
theorem edge_ends {d r : ℕ} (odd : d % 2 = 1) (hd : 2 ≤ d) (W : LerProof.Memory.Weights) : ∀ e ∈ (LerProof.Memory.heavy W d r).graph, e.D.length = 1 ∨ e.D.length = 2 := fun e he => by
  obtain ⟨i, hi, rfl⟩ := List.mem_map.1 he
  obtain ⟨s, hs, rfl⟩ := LerProof.Memory.edge_step (List.mem_range.1 hi)
  obtain ⟨h₁, h₂, h₃, h₄, -⟩ := LerProof.Memory.step_ends odd hs
  show ([(LerProof.Memory.net d r).u _, (LerProof.Memory.net d r).v _].filter (· < (LerProof.Memory.net d r).n)).length = 1 ∨
    ([(LerProof.Memory.net d r).u _, (LerProof.Memory.net d r).v _].filter (· < (LerProof.Memory.net d r).n)).length = 2
  rw [LerProof.Memory.net_u hs, LerProof.Memory.net_v hs]
  rcases h₁ with ⟨h, h'⟩ | ⟨h, mem⟩
  · rcases h₃ with ⟨h₃, -⟩ | ⟨h₃, mem'⟩
    · omega
    · have b := (LerProof.Memory.number_lt mem' h₄ h₃).1
      rw [LerProof.Memory.number_near h]; simp [b]
  · have a := (LerProof.Memory.number_lt mem h h₂).1
    rcases h₃ with ⟨h₃, -⟩ | ⟨h₃, mem'⟩
    · rw [LerProof.Memory.number_far h₃ (by omega)]; simp [a]
    · have b := (LerProof.Memory.number_lt mem' h₄ h₃).1
      simp [a, b]
end Flips

/-! ## The bits of the decoder in the order of the program -/

section
variable {order : List ℕ} {K : ℕ}

/-- The first `N` bits in the other order, and the others as they are -/
def turnFirst (order : List ℕ) (K N v : ℕ) : ℕ := turnBits order K N v ^^^ (v >>> N) <<< N

theorem turnFirst_moves (h : Turned order K) (N : ℕ) : Moves (turnFirst order K N) := fun a b => by
  simp only [turnFirst, turned_xor h, Nat.shiftRight_xor_distrib, Nat.shiftLeft_xor_distrib]
  ac_rfl

theorem turn_lt (h : Turned order K) {M j : ℕ} (hj : j < M * K) : turn order K j < M * K := by
  have a := (turn_parts h j).1
  rw [← Nat.div_lt_iff_lt_mul h.pos, a, Nat.div_lt_iff_lt_mul h.pos]; exact hj
theorem unturn_lt (h : Turned order K) {M j : ℕ} : unturn order K j < M * K ↔ j < M * K := by
  have a := (unturn_parts h j).1
  rw [← Nat.div_lt_iff_lt_mul h.pos, a, Nat.div_lt_iff_lt_mul h.pos]

theorem turnFirst_join (h : Turned order K) {M x : ℕ} (hx : x < 2 ^ (M * K)) (y : ℕ) :
    turnFirst order K (M * K) (x + 2 ^ (M * K) * y) = turnBits order K (M * K) x + 2 ^ (M * K) * y ∧
      turnBits order K (M * K) x + 2 ^ (M * K) * y = turnBits order K (M * K) x ||| y <<< (M * K) := by
  have small : turnBits order K (M * K) x < 2 ^ (M * K) := Nat.lt_pow_two_of_testBit _ fun i hi => by
    rw [testBit_turned h, decide_eq_false (fun lt => by have := (unturn_lt h).1 lt; omega), Bool.false_and]
  constructor
  · refine Nat.eq_of_testBit_eq fun i => ?_
    rw [turnFirst, Nat.testBit_xor, testBit_turned h, Nat.testBit_shiftLeft, Nat.testBit_shiftRight, Nat.add_comm x, Nat.testBit_two_pow_mul_add _ hx, Nat.testBit_two_pow_mul_add _ hx,
      Nat.add_comm _ (2 ^ (M * K) * y), Nat.testBit_two_pow_mul_add _ small, testBit_turned h]
    by_cases hi : i < M * K
    · have := (unturn_lt h).2 hi
      simp [hi, this, Nat.not_le.2 hi]
    · have : ¬ unturn order K i < M * K := fun lt => hi ((unturn_lt h).1 lt)
      have ge := Nat.not_lt.1 hi
      simp [hi, this, ge]
  · rw [Nat.shiftLeft_eq, Nat.mul_comm y, Nat.add_comm, Nat.or_comm]
    exact (Nat.two_pow_add_eq_or_of_lt small y)
end

namespace Every
variable {M : Every n}

/-- **The edges of the graph are what single errors flip**, for every number of rounds `k + 1`. -/
theorem edges_are {reach : LerProof.Memory.Reach} {spare : ℕ} {qubits results : List ℕ} (counts : M.Counts reach spare) (links : M.Links qubits results) (k : ℕ) : M.EdgesAre k := by
  obtain ⟨odd, hd, α₀, β₀, small4⟩ := counts.odd
  have g := links.gets
  have turns := links.turns
  let S := M.stored
  let w := S.found
  let d := M.ends.distance
  let K := M.more + 1
  let N := (k + 2) * K
  let G := (LerProof.Memory.heavy M.weights d (k + 1)).graph
  have hd2 : 2 ≤ d := by have := hd; omega
  have zero : w.a.size = 0 := links.calm.sizes.1.symm.trans links.same.sizes.1
  let R := w.reading S.first S.more
  have cs : R.cs.length = S.more + 1 := by simp [R, Stored.Local.reading]
  have ds : R.ds.length = S.more + 1 := by simp [R, Stored.Local.reading]; exact g.last
  have size : ((R.ordered M.order).bits 1 k).length = N := ReadsAs.ordered_length turns 1 k
  have nodes : (LerProof.Memory.net d (k + 1)).n = N := by
    refine Eq.trans ?_ size
    exact ((ReadsAs.bits_length (s := 1) (k := k) links.same.reading 1 1).trans (List.length_map _)).symm
  obtain ⟨T, table⟩ := Stored.table_eq links.fits g links.runs links.calm k
  have range : 0 < 15 ∧ 0 < M.ends.top.2 ∧ 15 * M.ends.top.1 ≤ M.ends.top.2 * 15 := ⟨by omega, β₀, by omega⟩
  let A := S.told_ w k
  let A' : Asked := { A with bits := (R.ordered M.order).bits 1 k }
  let ops := Noise.asOps terms 15 (unroll (S.laps.circuit k)) (S.laps.does k) 1
  -- the table of the program
  have seen : (Below.all (A.circuit terms 15 (unroll (S.laps.circuit k)) (S.laps.does k) 1 1 15).turns ops {}).flips = T.flatMap fun f => f.sets.map (·.1) :=
    Flips.table_flips (Laps.steps_right links.runs.right) table (Laps.can_right links.can) range 1 15
  -- the same with the checks in the order of the graph
  have follows := (links.same.follows (A := A') links.can (s := 1) (k := k) rfl (by
    show [(w.row.map (w.at_ k + ·)).map (1 + ·)] = _; rw [Stored.value_eq (S := S), zero]; rfl) 1 1 {} {} fun _ _ => ⟨rfl, rfl⟩).2
  rw [Flips.scaled_one] at follows
  have flips (v : ℕ) : v ∈ (Below.all (A'.circuit terms 15 (unroll (S.laps.circuit k)) (S.laps.does k) 1 1 15).turns ops {}).flips ↔
      v ∈ (Below.all (LerProof.memory d (k + 1) 1 1).turns (LerProof.memory d (k + 1) 1 1).ops {}).flips := Flips.flips_perm follows v
  have moved : (A.circuit terms 15 (unroll (S.laps.circuit k)) (S.laps.does k) 1 1 15).turns =
      fun i => turnFirst M.order K N ((A'.circuit terms 15 (unroll (S.laps.circuit k)) (S.laps.does k) 1 1 15).turns i) := funext fun i => by
    show parities _ (R.bits (1 + w.a.size) k ++ A.parts.map (·.results)) = turnFirst _ _ _ (parities _ ((R.ordered M.order).bits 1 k ++ A.parts.map (·.results)))
    have len : (R.bits (1 + w.a.size) k).length = N := by rw [zero, ReadsAs.bits_cells (K := K) cs ds]; simp [N, List.length_flatMap]
    have lt : parities (fun j => decide (j = i)) ((R.ordered M.order).bits 1 k) < 2 ^ N := by have := LerProof.Tables.parities_lt (fun j => decide (j = i)) ((R.ordered M.order).bits 1 k); rwa [size] at this
    rw [LerProof.parities_join, LerProof.parities_join, size, len, (turnFirst_join turns lt _).1, zero,
      parities_turned turns _ (b' := (R.ordered M.order).bits 1 k) (ReadsAs.bits_ordered turns cs ds 1 k), size]
  have back : (Below.all (A.circuit terms 15 (unroll (S.laps.circuit k)) (S.laps.does k) 1 1 15).turns ops {}).flips =
      (Below.all (A'.circuit terms 15 (unroll (S.laps.circuit k)) (S.laps.does k) 1 1 15).turns ops {}).flips.map (turnFirst M.order K N) := by
    rw [moved, ← Flips.flips_moved, ← Below.all_moved (turnFirst_moves turns N)]
    congr 2
    simp only [Below.moved, (turnFirst_moves turns N).zero]; rfl
  -- the edges
  have small : ∀ e ∈ G, ∀ i ∈ e.D, i < N := fun e he i hi => by
    obtain ⟨j, -, rfl⟩ := List.mem_map.1 he
    have := (List.mem_filter.1 hi).2
    rw [← nodes]; exact of_decide_eq_true this
  have number (e : Edge) (he : e ∈ G) : turnFirst M.order K N (e.dets + 2 ^ N * e.obs) = DecoderProof.flips (e.D.map (turn M.order K)) ||| e.obs <<< N := by
    have lt : e.dets < 2 ^ N := by
      have : ∀ l : List ℕ, (∀ i ∈ l, i < N) → DecoderProof.flips l < 2 ^ N := by
        intro l
        induction l with
        | nil => exact fun _ => Nat.two_pow_pos _
        | cons i l ih => exact fun s => Nat.xor_lt_two_pow (Nat.pow_lt_pow_right (by omega) (s i List.mem_cons_self)) (ih fun j hj => s j (List.mem_cons_of_mem _ hj))
      exact this _ (small e he)
    obtain ⟨h₁, h₂⟩ := turnFirst_join turns lt e.obs
    rw [h₁, h₂, flips_turned turns (small e he)]; rfl
  have edge (v : ℕ) : v ∈ M.edges k ↔ ∃ e ∈ G, v = DecoderProof.flips (e.D.map (turn M.order K)) ||| e.obs <<< N := by
    have len : (S.told_ w k).bits.length = N := by
      show (R.bits (1 + w.a.size) k).length = N
      rw [zero, ReadsAs.bits_cells (K := K) cs ds]; simp [N, List.length_flatMap]
    rw [edges, List.mem_map, graph]
    show (∃ e ∈ turnedEdges M.order K G, (e.dets ||| e.obs <<< (S.told_ w k).bits.length) = v) ↔ _
    rw [len, turnedEdges]
    simp only [List.mem_map, exists_exists_and_eq_and]
    exact exists_congr fun e => and_congr_right fun _ => eq_comm
  have nothing (u : ℕ) (h : turnFirst M.order K N u = 0) : u = 0 := by
    have join := Nat.mod_add_div u (2 ^ N)
    have lt := Nat.mod_lt u (Nat.two_pow_pos N)
    have h : turnBits M.order K N (u % 2 ^ N) + 2 ^ N * (u / 2 ^ N) = 0 := (turnFirst_join turns lt _).1.symm.trans ((congrArg _ join).trans h)
    have h₁ : turnBits M.order K N (u % 2 ^ N) = 0 := by omega
    have h₂ : 2 ^ N * (u / 2 ^ N) = 0 := by omega
    have h₃ := turned_inj turns lt (Nat.two_pow_pos N) (h₁.trans (turned_zero turns N).symm)
    omega
  refine ⟨fun e he => ?_, T, table, fun v => ⟨fun hv => ?_, fun ⟨nz, hv⟩ => ?_⟩⟩
  · obtain ⟨e', he', rfl⟩ := List.mem_map.1 he
    have := Flips.edge_ends odd hd2 M.weights e' he'
    simpa only [List.length_map] using this
  · obtain ⟨e, he, rfl⟩ := (edge v).1 hv
    have mem : e.dets + 2 ^ N * e.obs ∈ LerProof.Memory.signs d (k + 1) := (Flips.mem_signs odd hd2 M.weights _).2 ⟨e, he, by rw [nodes]⟩
    have hit := (flips _).2 ((Flips.memory_flips (a := 1) (b := 1) odd hd2 (Nat.le_add_left 1 k) _).2 mem)
    rw [← number e he]
    refine ⟨fun h => ?_, ?_⟩
    · refine Flips.sign_ne odd hd2 (r := k + 1) ?_
      rwa [← nothing _ h]
    · rw [← seen, back]; exact List.mem_map_of_mem hit
  · rw [← seen, back] at hv
    obtain ⟨u, hu, rfl⟩ := List.mem_map.1 hv
    rcases (Flips.memory_flips (a := 1) (b := 1) odd hd2 (Nat.le_add_left 1 k) u).1 ((flips u).1 hu) with rfl | mem
    · exact absurd (turnFirst_moves turns N).zero nz
    · obtain ⟨e, he, rfl⟩ := (Flips.mem_signs odd hd2 M.weights _).1 mem
      rw [nodes, number e he]
      exact (edge _).2 ⟨e, he, rfl⟩
end Every
end LogicalQ
