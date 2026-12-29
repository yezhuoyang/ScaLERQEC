import LogicalQ.BridgeEdges
import LogicalQ.NearCurve
/-!
# One theorem for a memory and for many decoders: the weights of the edges are between two tables

`Every.holds` is about the decoders that answer with a lightest set for the weights of the theorem.  A program that people use has its own weights, often the logarithms of the
rates of the edges, and it rounds them.  `Every.holds_near` has the same form and the same proof of the circuit, for **every** weights that are between two tables, up to one factor.
These are the weights that the program really uses, after all rounding.
-/
set_option linter.dupNamespace false
namespace LogicalQ
open Noise (Asked Laps ReadsAs Matches Model)
open LerProof (otherBit)
open LerProof.Memory (Weights Reach CountedNear Curve FewerNear)
open LerProof.Memory.Ways (Windowed Least calm)
variable {n : ℕ}

namespace Every
variable (M : Every n)

/-- **The weights `w` of the edges are between the tables**, up to one factor, in the graph for `k + 1` rounds: `w i` is the weight of its edge `i`. -/
def Between (low : List ℕ) (x k : ℕ) (w : ℕ → ℕ) : Prop := LerProof.Memory.Between M.weights low x M.ends.distance (k + 1) w
/-- **The graph for `k + 1` rounds with the weights `w`** -/
def graphOf (k : ℕ) (w : ℕ → ℕ) : DecoderProof.Graph := turnedEdges M.order (M.more + 1) (LerProof.Memory.graphOf M.ends.distance (k + 1) w)

/-- **What the assertion means**: it holds for each weights between the tables, and there are such weights. -/
def HoldsForWeights (low : List ℕ) (x k : ℕ) : Prop :=
  (∃ w, M.Between low x k w) ∧ ∀ w, M.Between low x k w → (M.stored.at_ k).HoldsForLightest (M.graphOf k w)

/-- **What the kernel counts for the ends**, as `Counts`, with the slack `2 x` of both sides -/
structure CountsNear (low : List ℕ) (x : ℕ) (reach : Reach) (spare : ℕ) : Prop where
  odd : M.ends.distance % 2 = 1 ∧ 3 ≤ M.ends.distance ∧ 0 < M.ends.top.1 ∧ 0 < M.ends.top.2 ∧ 4 * M.ends.top.1 ≤ M.ends.top.2
  fair : M.weights.Fair low x
  below : low.length ≤ 6 ∧ ∀ i < 6, low.getD i 0 ≤ M.weights.mid.getD i 0
  upper : CountedNear M.weights M.ends.distance (2 * x) reach (Curve reach.errors ((M.ends.distance + 1) / 2) (((reach.den : ℚ) / reach.num) ^ M.weights.top)
    ((M.ends.top.1 : ℚ) / M.ends.top.2) (M.ends.coefficients.map Short.value)) = true
  left : CountedNear M.weights M.ends.distance (2 * x) { reach with errors := (M.ends.distance + 1) / 2 - 1 + M.ends.leaving.length }
    (fun N _ _ => FewerNear M.weights M.ends.distance M.ends.short (2 * x) ((M.ends.distance + 1) / 2 - 1 + M.ends.leaving.length) (M.ends.leaving.map Short.value) N) = true
  sure : LerProof.Memory.Ways.Meets M.weights M.ends.distance (M.ends.distance - 1) spare M.ends.sets.1.value M.ends.sets.2.value = true
  place : spare + M.weights.stages M.ends.distance 0 M.ends.distance + 2 * x <
    M.weights.height M.ends.distance M.ends.distance + (M.ends.distance + 1) / 2 * max (M.weights.side + M.weights.side) (M.weights.steep + M.weights.level)
  lower : Windowed M.ends.distance M.ends.window (Least M.ends.distance M.ends.four M.ends.ten M.ends.first.value M.ends.second.value ((M.ends.top.1 : ℚ) / M.ends.top.2)) = true

variable {M}
/-- There are such weights: the largest numbers of the table. -/
theorem CountsNear.some {low : List ℕ} {x spare : ℕ} {reach : Reach} (counts : M.CountsNear low x reach spare) (k : ℕ) : ∃ w, M.Between low x k w := by
  refine ⟨fun i => M.weights.most x M.ends.distance ((LerProof.Memory.steps M.ends.distance (k + 1)).getD i default), 1, Nat.one_pos, fun i _ => ⟨?_, by rw [Nat.one_mul]⟩⟩
  rw [Nat.one_mul]
  beta_reduce
  generalize (LerProof.Memory.steps M.ends.distance (k + 1)).getD i default = e
  unfold LerProof.Memory.Weights.least LerProof.Memory.Weights.most
  split
  · omega
  · next h =>
    rw [LerProof.Memory.Weights.weight, LerProof.Memory.Weights.weight, if_neg h, if_neg h, LerProof.Memory.Weights.kind, LerProof.Memory.Weights.kind]
    generalize LerProof.Memory.kinds.idxOf _ = j
    obtain ⟨short, all⟩ := counts.below
    by_cases lt : j < 6
    · exact all j lt
    · show low.getD j 0 ≤ _
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_none (by omega)]; exact Nat.zero_le _

/-- **The theorem**: for every number of rounds `n = k + 1`, every `p` in the range, every state at the beginning, all weights between the tables, and every decoder that answers with a
lightest set of edges for these weights. -/
theorem holds_near {low : List ℕ} {x : ℕ} {reach : Reach} {spare : ℕ} {qubits results : List ℕ} (counts : M.CountsNear low x reach spare) (links : M.Links qubits results)
    (begins : M.memory.start.Meets M.memory.begins) (keeps : M.memory.round.Meets M.memory.keeps) (ends : M.memory.finish.Meets M.memory.ends) (fits : M.memory.fits = true) (k : ℕ) {weigh : ℕ → ℕ}
    (between : M.Between low x k weigh) : (M.stored.at_ k).HoldsForLightest (M.graphOf k weigh) := by
  obtain ⟨odd, hd, α₀, β₀, small4⟩ := counts.odd
  have h := links.fits
  have g := links.gets
  have r := links.runs
  have c := links.calm
  have turns := links.turns
  let S := M.stored
  let w := S.found
  let d := M.ends.distance
  let K := M.more + 1
  let N := (k + 2) * K
  have β₁ : (0 : ℚ) < M.ends.top.2 := by exact_mod_cast β₀
  have size : (((w.reading S.first S.more).ordered M.order).bits 1 k).length = N :=
    ReadsAs.ordered_length turns 1 k
  have nodes : (LerProof.Memory.net d (k + 1)).n = N := by
    refine Eq.trans ?_ size
    exact ((ReadsAs.bits_length (s := 1) (k := k) links.same.reading 1 1).trans (List.length_map _)).symm
  have small : ∀ e ∈ LerProof.Memory.graphOf d (k + 1) weigh, ∀ i ∈ e.D, i < N := fun e he i hi => by
    obtain ⟨j, -, rfl⟩ := List.mem_map.1 he
    have := (List.mem_filter.1 hi).2
    rw [← nodes]; exact of_decide_eq_true this
  refine ⟨Experiment.right_one rfl begins keeps ends fits, S.laps.given k, S.told_ w k, [], Stored.same_eq h r k, Stored.asked_eq h g k, fun V fitted inside x hx => ?_⟩
  obtain rfl : x = [] := List.length_eq_zero_iff.1 hx
  refine ⟨_, Stored.start_eq h k, LerProof.Memory.Lightest.exists _, fun D hD b hb => ?_⟩
  obtain ⟨h0, h1⟩ := in_range inside
  have names : terms.Right (S.noise.values V) (V.number "p") := fun x hx => by
    obtain rfl := List.mem_singleton.1 hx
    refine ⟨Nat.one_pos, ?_⟩
    show (Model.values _ V).number "p" = _
    have : Model.values S.noise V = V := by unfold Model.values; rw [show S.noise.lets = [] from links.lets]; rfl
    rw [this]; simp
  have noise : S.noise.IsNoiseOf S.data S.resting (Noise.unroll (S.laps.circuit k)) := Laps.noise links.tick (links.noise 0 (by omega)) (links.noise 1 (by omega)) (links.noise 2 (by omega))
  have limit (a b : ℕ) (le : (a : ℝ) / b ≤ M.ends.top.1 / M.ends.top.2) : (a : ℚ) / b ≤ M.ends.top.1 / M.ends.top.2 := (Rat.cast_le (K := ℝ)).1 (by push_cast; exact le)
  have quarter (a b : ℕ) (hb : 0 < b) (le : (a : ℝ) / b ≤ M.ends.top.1 / M.ends.top.2) : 4 * a ≤ b := by
    refine LerProof.quarter hb (limit a b le) ?_
    rw [← mul_div_assoc, div_le_one β₁]; exact_mod_cast small4
  let D' := fun s => D (turnBits M.order K N s)
  have hD' : LerProof.Memory.Lightest (LerProof.Memory.graphOf d (k + 1) weigh) D' := lightest_turned turns small hD
  have event : (S.told_ w k).holds D = (S.told_ w k).tells fun x y => otherBit y (D x) := by
    funext r v; simp only [Asked.holds, Asked.tells, Stored.at_other]
  show S.noise.Ends S.resting n [([], false)] (S.laps.given k) (Noise.unroll (S.laps.circuit k)) V [] ((S.told_ w k).holds D) b.1 (b.2.at V)
  rw [event]
  have range : 0 < 15 ∧ 0 < M.ends.top.2 ∧ 15 * M.ends.top.1 ≤ M.ends.top.2 * 15 := ⟨by omega, β₀, by omega⟩
  rcases M.ends.ends_at V (k + 1) b hb with ⟨sign, value⟩ | ⟨sign, value⟩ | ⟨sign, long, value⟩ | ⟨sign, long, value⟩
  · rw [sign, value]
    refine Stored.law_ordered h g r c turns links.same links.can range α₀ noise _ (curveLow_continuous _ _ _ _ _ _ (k + 1)) (s := .ge) (fun a b hb le => ?_) fitted names h0 h1
    refine le_trans (le_of_eq ?_) (Rat.cast_le (K := ℝ).2 (LerProof.memory_least_other counts.lower (k + 1) a b odd hd (Nat.le_add_left 1 k) hb
      (by have := quarter a b hb le; omega) (div_pos (by exact_mod_cast α₀) β₁) (limit a b le) D'))
    rw [curveLow, LerProof.Memory.Ways.least]; push_cast; rfl
  · rw [sign, value]
    refine Stored.law_ordered h g r c turns links.same links.can range α₀ noise _ (curveHigh_continuous _ _ (k + 1)) (s := .le) (fun a b hb le => ?_) fitted names h0 h1
    refine le_trans (Rat.cast_le (K := ℝ).2 (LerProof.memory_curve_near counts.fair counts.upper (k + 1) a b odd hd (Nat.le_add_left 1 k) hb
      (by have := quarter a b hb le; omega) (limit a b le) between hD')) (le_of_eq ?_)
    rw [curveHigh]; push_cast; rw [poly_cast]; push_cast; rfl
  · rw [sign, value]
    refine Stored.law_ordered h g r c turns links.same links.can range α₀ noise _ (curveInside_continuous _ _ _ (k + 1)) (s := .le) (fun a b hb le => ?_) fitted names h0 h1
    refine le_trans (Rat.cast_le (K := ℝ).2 (LerProof.memory_inside_near counts.fair counts.upper counts.left (k + 1) a b odd hd (Nat.le_add_left 1 k) hb
      (by have := quarter a b hb le; omega) (limit a b le) between hD')) (le_of_eq ?_)
    have long : M.ends.short ≤ k + 1 := long
    rw [curveInside, if_pos long]; push_cast; rw [poly_cast, poly_cast]; push_cast; rfl
  · rw [sign, value]
    refine Stored.law_ordered h g r c turns links.same links.can range α₀ noise _ (curveSure_continuous _ _ _ (k + 1)) (s := .ge) (fun a b hb le => ?_) fitted names h0 h1
    refine le_trans (le_of_eq ?_) (Rat.cast_le (K := ℝ).2 (LerProof.memory_meets_near counts.fair counts.sure counts.place (k + 1) a b odd hd (by have := long; omega) hb (quarter a b hb le) between hD'))
    rw [curveSure, calm]; push_cast; rfl

/-- The same as one statement -/
theorem holds_weights {low : List ℕ} {x : ℕ} {reach : Reach} {spare : ℕ} {qubits results : List ℕ} (counts : M.CountsNear low x reach spare) (links : M.Links qubits results)
    (begins : M.memory.start.Meets M.memory.begins) (keeps : M.memory.round.Meets M.memory.keeps) (ends : M.memory.finish.Meets M.memory.ends) (fits : M.memory.fits = true) (k : ℕ) :
    M.HoldsForWeights low x k := ⟨counts.some k, fun _ between => holds_near counts links begins keeps ends fits k between⟩

/-! ## The edges are what single errors flip -/

/-- Other weights, but the same edges -/
theorem graphOf_edges (k : ℕ) (w : ℕ → ℕ) : (M.graphOf k w).map (fun e => (e.dets, e.obs)) = (M.graph k).map fun e => (e.dets, e.obs) := by
  simp only [graphOf, graph, turnedEdges, LerProof.Memory.graphOf, LerProof.Net.graph, List.map_map]; rfl

open Noise in
open LerProof (parities) in
open DecoderProof (pick Choice Graph Edge) in
/-- `edges_are` without the counts: only the numbers of the range and the distance matter. -/
theorem edges_odd {qubits results : List ℕ}
    (size : M.ends.distance % 2 = 1 ∧ 3 ≤ M.ends.distance ∧ 0 < M.ends.top.1 ∧ 0 < M.ends.top.2 ∧ 4 * M.ends.top.1 ≤ M.ends.top.2) (links : M.Links qubits results) (k : ℕ) : M.EdgesAre k := by
  obtain ⟨odd, hd, α₀, β₀, small4⟩ := size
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

/-! ## The theorem as people read it -/

variable (M)
/-- `14 to 18` -/
def span (a b : ℕ) : String := if a = b then toString a else s!"{a} to {b}"
/-- What an edge weighs, if the tables have one number for all steps between two levels -/
def tables (low : List ℕ) (x : ℕ) : String := match low, M.weights.mid with
  | [a, b, c, d, time, level], [a', b', c', d', time', level'] => if a = b ∧ a = c ∧ a = d ∧ a' = b' ∧ a' = c' ∧ a' = d' then
      s!"{span a a'} from a level to the next one, {span level level'} in a level, {span time time'} in time, and {span (M.weights.side - x) (M.weights.side + x)} if it flips one bit alone" else "?"
  | _, _ => "?"
/-- **For which decoders it is** -/
def decodersNear (low : List ℕ) (x : ℕ) : List String := [
  "c ← D(d), for every decoder D with",
  "  c = L(C), where ∂C = d, and C is a lightest such set of edges",
  s!"  an edge is what one error of {M.noise.name}{Noise.given (M.noise.parameters.flatMap (·.1))} flips: one or two bits of d, and maybe L",
  "  its weights can be any numbers in these ranges, all times one factor:",
  s!"  {M.tables low x}",
  "  a check on the columns l − 1 and l of the qubits has the level l"]
/-- **The theorem that people read** -/
def saidNear (low : List ℕ) (x : ℕ) : List String :=
  [s!"theorem {M.name} (n : ℕ) (p : ℝ)", s!"n ≥ 1, 0 ≤ p ≤ {(Noise.Rate.div (whole M.ends.top.1) (whole M.ends.top.2)).text}", "{ any state }"] ++ M.endsText ++ M.programs .n ++ M.decodersNear low x
end Every
end LogicalQ
