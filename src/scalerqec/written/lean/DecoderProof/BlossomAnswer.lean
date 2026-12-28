import DecoderProof.BlossomStages
import DecoderProof.BlossomPaths
import DecoderProof.Pairing
import DecoderProof.Loosely
import DecoderProof.Laid
/-!
# The matching decoder finds a lightest correction

`answer_right` is the last loop.  `right` and `lightest` put all loops together: the whole program with names, for every graph with at most two ends
at each edge.
-/
namespace DecoderProof.IR.Named
open Rows Net

/-- What the pairs cost, in both orders. -/
def prices (k : Nat) (C : Nat → Nat) : Table k := fun u v => if u.val < v.val then C (64 * u + v) else if v.val < u.val then C (64 * v + u) else 0

theorem prices_sym {k : Nat} {C : Nat → Nat} (u v : Fin k) : prices k C u v = prices k C v u := by
  unfold prices
  rcases Nat.lt_trichotomy u.val v.val with h | h | h
  · rw [if_pos h, if_neg (Nat.lt_asymm h), if_pos h]
  · rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega)]
  · rw [if_neg (Nat.lt_asymm h), if_pos h, if_pos h]

namespace Blossom
variable {B : Board} [good : B.Good] {σ : State} {Q : State → Prop} {k : Nat}

/-- **The paths of all pairs together.** -/
theorem answer_right {sure : Bool} {M : Map k} {node : Nat → Nat} (hk : k ≤ 64) (MM : ∀ v, M (M v) = v) (moved : ∀ v, M v ≠ v) (w11 : ∀ v : Fin k, σ.word 11 v = M v)
    (one : ∀ i j, i < k → j < k → node i = node j → i = j)
    (cost : ∀ u v, u < v → v < k → Cost B 8388608 (node u) (node v) (σ.word 6 (64 * u + v)) (σ.word 7 (64 * u + v)))
    (zero : σ.var 127 = 0) (to : σ.var 128 = k) (has : σ.var 129 = 64) (none : σ.var 126 = 0)
    (few : sure = true → ∀ v, prices k (σ.word 6) v (M v) < 8388608) (enough : sure = true → k ≤ σ.turns)
    (h : ∀ τ, ∀ x : Choice, (∀ v ≤ B.detectors, B.net.sees x v = true ↔ ∃ i : Fin k, node i = v) →
      (2 * B.graph.weight x : Int) ≤ total (fun v => (prices k (σ.word 6) v (M v) : Int)) → B.graph.observables x = τ.var 126 → Q τ) :
    wlp B sure answer Q σ := by
  refine fors_if (fun j τ => ∃ x : Choice, (∀ v ≤ B.detectors, B.net.sees x v = true ↔ ∃ i : Fin k, (i.val < j ∨ (M i).val < j) ∧ node i = v) ∧
      ((2 * B.graph.weight x : Int) ≤ total fun v => if v.val < j ∨ (M v).val < j then (prices k (σ.word 6) v (M v) : Int) else 0) ∧
      B.graph.observables x = τ.var 126) 0 zero to has hk (by decide) (fun s => by have := enough s; omega) ?_ (fun j τ hj same eq ⟨x, odd, le, obs⟩ _ => ?_)
    fun τ same ⟨x, odd, le, obs⟩ _ => h τ x (fun v hv => (odd v hv).trans ⟨fun ⟨i, _, e⟩ => ⟨i, e⟩, fun ⟨i, e⟩ => ⟨i, .inl i.isLt, e⟩⟩)
      (Int.le_trans le (Int.le_of_eq (total_congr fun v => if_pos (.inl v.isLt)))) obs
  · obtain ⟨x, s, l, o⟩ := Board.Way.none (B := B) (p := 0)
    refine ⟨x, fun v hv => ?_, ?_, o.trans none.symm⟩
    · rw [s v hv]; simp
    · have := total_nonneg (φ := fun v : Fin k => if v.val < 0 ∨ (M v).val < 0 then (prices k (σ.word 6) v (M v) : Int) else 0) fun v => by
        split
        · exact Int.natCast_nonneg _
        · exact Int.le_refl _
      omega
  have e6 := same.word 6 (by decide)
  have e7 := same.word 7 (by decide)
  obtain ⟨j, rfl⟩ : ∃ i : Fin k, i.val = j := ⟨⟨j, hj⟩, rfl⟩
  have e11 : τ.word 11 j = M j := by rw [same.word 11 (by decide)]; exact w11 j
  have hM := (M j).isLt
  run_if answer.body
  simp only [e6, e7, eq, e11]
  small
  refine ⟨fun _ => by omega, fun _ => ⟨fun lt => ⟨fun _ => by omega, fun _ => ⟨fun s => ?_, fun low => ⟨fun _ => by omega, fun _ => ⟨?_, fun _ => by omega⟩⟩⟩⟩, fun ge => ⟨?_, fun _ => by omega⟩⟩⟩
  · have := few s j
    unfold prices at this; rwa [if_pos lt] at this
  · have way := (cost j (M j) lt hM).way low
    have price : prices k (σ.word 6) j (M j) = σ.word 6 (64 * j + M j) := if_pos lt
    rw [← price] at way
    obtain ⟨y, odd', le', obs'⟩ := Board.join MM one (d := prices k (σ.word 6)) prices_sym lt way odd le
    exact ⟨y, odd', le', by rw [obs', obs]⟩
  · -- the partner has been earlier
    have ne : (M j).val ≠ j.val := fun e => moved j (Fin.ext e)
    have same (v : Fin k) : (v.val < j.val + 1 ∨ (M v).val < j.val + 1) = (v.val < j.val ∨ (M v).val < j.val) := propext (by
      by_cases a : v = j
      · subst a; omega
      · have a' : v.val ≠ j.val := fun e => a (Fin.ext e)
        by_cases b : M v = j
        · have : M j = v := by rw [← b, MM]
          rw [this] at ge ne; omega
        · have b' : (M v).val ≠ j.val := fun e => b (Fin.ext e)
          omega)
    exact ⟨x, fun v hv => by simp only [same]; exact odd v hv, by simp only [same]; exact le, obs⟩

/-! ## The nodes -/

omit good in
theorem par_tot {n : Nat} {s : Nat → Bool} : par n s = decide ((tot n fun v => (s v).toNat) % 2 = 1) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [par, tot, ih]
    cases s n <;> by_cases h : (tot n fun v => (s v).toNat) % 2 = 1 <;> simp [h] <;> omega

/-- Whether a node is one of those to be paired: a detector that fired, and the boundary if their number is odd. -/
def odd (B : Board) (s v : Nat) : Bool := if v < B.detectors then s.testBit v else decide ((tot B.detectors fun v => (s.testBit v).toNat) % 2 = 1)

/-- All sets of edges with this syndrome are odd at the same nodes. -/
theorem sees_odd (pairs : B.Pairs) {x : Choice} {v : Nat} (hv : v ≤ B.detectors) : B.net.sees x v = odd B (B.graph.syndrome x) v := by
  unfold odd; split
  · exact (pairs.sees_bit ‹_›).symm
  · have all := sees_nodes (N := B.net) (x := x) (S := fun _ => true)
    simp only [Bool.xor_self, Bool.and_false, par_false, Bool.true_and, par] at all
    rw [show v = B.detectors by omega, ← par_tot, par_congr (g := B.net.sees x) fun i hi => pairs.sees_bit hi]
    revert all
    show (B.net.sees x B.detectors ^^ par B.detectors (B.net.sees x)) = false → _
    cases B.net.sees x B.detectors <;> cases par B.detectors (B.net.sees x) <;> decide

/-- Two sets of edges that are odd at the same nodes have the same syndrome. -/
theorem syndrome_odd (pairs : B.Pairs) {x : Choice} {s : Nat} (small : s < 2 ^ B.detectors) (h : ∀ v ≤ B.detectors, B.net.sees x v = odd B s v) :
    B.graph.syndrome x = s := by
  refine Nat.eq_of_testBit_eq fun v => ?_
  by_cases hv : v < B.detectors
  · rw [pairs.sees_bit hv, h v (Nat.le_of_lt hv), odd, if_pos hv]
  · rw [Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le small (Nat.pow_le_pow_right (by decide) (Nat.le_of_not_lt hv)))]
    have := syndrome_sum (v := v) B.graph x good.once
    rw [show (fun e => (x e && ((B.graph[e]?.map Edge.D).getD []).contains v).toNat) = fun e => (x e && (B.ends e).contains v).toNat from rfl,
      xorAll_par, par_congr (g := fun _ => false) fun e _ => ?_, par_false] at this
    · revert this
      show Bool.toNat _ = 0 → _
      cases (B.graph.syndrome x).testBit v with
      | false => exact fun _ => rfl
      | true => exact fun h => (nomatch h)
    · have : (B.ends e).contains v = false := by
        rw [← Bool.not_eq_true, List.contains_iff_mem]
        exact fun q => hv (good.ends_lt q)
      rw [this, Bool.and_false]

/-- The list of the nodes. -/
structure Nodes (B : Board) (s k : Nat) (node : Nat → Nat) : Prop where
  low : ∀ i < k, node i ≤ B.detectors
  one : ∀ i j, i < k → j < k → node i = node j → i = j
  all : ∀ v ≤ B.detectors, odd B s v = true ↔ ∃ i < k, node i = v
  even : k % 2 = 0
  few : k ≤ 64

omit good in
theorem Nodes.of {s k : Nat} {node : Nat → Nat} (L : Listed s.testBit B.detectors k node) (few : k ≤ 64) (even : k % 2 = 0) : Nodes B s k node := by
  refine ⟨fun i hi => Nat.le_of_lt (L.fires i hi).1, fun i j hi hj e => ?_, fun v hv => ⟨fun o => ?_, fun ⟨i, hi, e⟩ => ?_⟩, even, few⟩
  · rcases Nat.lt_trichotomy i j with h | h | h
    · have := L.mono i j h hj; omega
    · exact h
    · have := L.mono j i h hi; omega
  · unfold odd at o; split at o
    · exact L.all v ‹_› o
    · rw [← L.count] at o; have := of_decide_eq_true o; omega
  · have := L.fires i hi; rw [e] at this; unfold odd; rw [if_pos this.1]; exact this.2

omit good in
theorem Nodes.rim {s k : Nat} {node node' : Nat → Nat} (L : Listed s.testBit B.detectors k node) (few : k ≤ 64) (is : k % 2 = 1)
    (hn : ∀ i, node' i = if i = k then B.detectors else node i) : Nodes B s (k + 1) node' := by
  have old {i : Nat} (hi : i < k) : node' i = node i := by rw [hn, if_neg (by omega)]
  have last : node' k = B.detectors := by rw [hn, if_pos rfl]
  refine ⟨fun i hi => ?_, fun i j hi hj e => ?_, fun v hv => ⟨fun o => ?_, fun ⟨i, hi, e⟩ => ?_⟩, by omega, by omega⟩
  · rw [hn]; split
    · exact Nat.le_refl _
    · exact Nat.le_of_lt (L.fires i (by omega)).1
  · by_cases a : i = k <;> by_cases b : j = k
    · omega
    · subst a; rw [last, old (by omega)] at e; have := (L.fires j (by omega)).1; omega
    · subst b; rw [last, old (by omega)] at e; have := (L.fires i (by omega)).1; omega
    · rw [old (by omega), old (by omega)] at e
      rcases Nat.lt_trichotomy i j with h | h | h
      · have := L.mono i j h (by omega); omega
      · exact h
      · have := L.mono j i h (by omega); omega
  · by_cases h : v < B.detectors
    · unfold odd at o; rw [if_pos h] at o
      obtain ⟨i, hi, e⟩ := L.all v h o
      exact ⟨i, by omega, by rw [old hi, e]⟩
    · exact ⟨k, by omega, by rw [last]; omega⟩
  · by_cases a : i = k
    · subst a; rw [last] at e; subst e; unfold odd; rw [if_neg (Nat.lt_irrefl _), ← L.count, is]; rfl
    · rw [old (by omega)] at e
      have := L.fires i (by omega); rw [e] at this; unfold odd; rw [if_pos this.1]; exact this.2

omit good in
theorem Priced.le [B.Good] {node C O S H R M : Nat → Nat} (P : Priced B k k node C O S H R M) (u v : Fin k) : prices k C u v ≤ 8388608 := by
  unfold prices; split
  · exact (P.cost u v u.isLt ‹_› v.isLt).low
  · split
    · exact (P.cost v u v.isLt ‹_› u.isLt).low
    · exact Nat.zero_le _

/-- Before the first search nothing is paired, and all heights are 0. -/
theorem Priced.rest {node C O S H R M : Nat → Nat} (P : Priced B k k node C O S H R M) :
    Rest 8388608 0 (prices k C) (tab k S) (tab k H) (lines k R) (dest k M) fun _ => 0 := by
  have h (u v : Fin k) : tab k H u v = if u = v then 1 else 0 := by
    show H (64 * u + v) = _
    rw [P.high u v u.isLt v.isLt]; simp [Fin.ext_iff, u.isLt]
  have c (u v : Fin k) : tab k S u v = 2 * prices k C u v := by
    show S (64 * u + v) = _
    rw [P.slack u v u.isLt v.isLt]; unfold prices
    simp only [u.isLt, v.isLt, and_true]
    repeat' split
    all_goals rfl
  have m (v : Fin k) : dest k M v = v := dest_eq (P.mate v v.isLt)
  have r (v : Fin k) : lines k R v v = v := dest_eq (by rw [P.row v v v.isLt v.isLt, if_pos ⟨rfl, v.isLt⟩])
  have z (v : Fin k) : prices k C v v = 0 := by unfold prices; rw [if_neg (Nat.lt_irrefl _), if_neg (Nat.lt_irrefl _)]
  have at' {u v : Fin k} (p : 0 < tab k H u v) : u = v := by rw [h] at p; split at p; assumption; omega
  refine ⟨⟨fun u v => ?_, fun v => by rw [h, if_pos rfl]; exact Nat.one_pos, fun u v w ne => ?_⟩, fun u v => by rw [c, c, prices_sym], fun v => by rw [c, z], fun v => ?_,
    ⟨fun v => by rw [m, m], fun v => .rfl, fun v => by rw [m, c, z], fun v w ne => by rw [h, if_neg ne]; exact Nat.zero_le _⟩, fun v _ w p => (at' p).symm,
    fun u v ne => by rw [h, c, if_neg ne]; omega, fun _ _ => rfl, fun u v => by rw [h]; split <;> omega, fun u v => by have := P.le u v; rw [c]; omega⟩
  · rw [h, h]; simp only [eq_comm]
  · rw [h, h, h, if_neg ne]
    by_cases a : u = v
    · subst a; rw [if_neg ne]; exact Nat.min_le_right _ _
    · rw [if_neg a]; exact Nat.min_le_left _ _
  · refine ⟨r v, fun x p => ?_, fun x p => ?_, fun x p ne => absurd (at' p).symm ne, fun x p => ?_, fun x y p q ne => absurd ((at' p).symm.trans (at' q)) ne⟩
    · rw [← at' p, r]; exact at' p ▸ p
    · rw [← at' p, r, r]
    · rw [← at' p, r, c, z]

/-- **No set of edges with the same syndrome is lighter than the pairs.** -/
theorem bound (pairs : B.Pairs) {s W : Nat} {node C O S H R M : Nat → Nat} {c h : Table k} {P' : Fin k → Map k} {f : Map k} {Y : Fin k → Int} (nodes : Nodes B s k node)
    (P : Priced B k k node C O S H R M) (rest : Rest 8388608 W (prices k C) c h P' f Y) (moved : ∀ v, f v ≠ v) {y : Choice} (same : B.graph.syndrome y = s) :
    total (fun v => (prices k C v (f v) : Int)) ≤ 2 * B.graph.weight y := by
  obtain ⟨ρ, own, sym, tri, edge, far⟩ := Board.gauge B 8388608
  obtain ⟨g, gg, gm, le⟩ := Board.partners own sym tri edge nodes.low nodes.one (x := y) fun v hv => by rw [sees_odd pairs hv, same]; exact nodes.all v hv
  refine Int.le_trans (lightest rest.heights rest.balanced rest.row.twice moved rest.row.tight rest.row.once gg gm) (Int.le_trans (total_le fun v => ?_) le)
  refine Int.ofNat_le.2 ?_
  have hu := nodes.low v v.isLt; have hv := nodes.low (g v) (g v).isLt
  unfold prices; split
  · obtain ⟨φ, d, e⟩ := (P.cost v (g v) v.isLt ‹_› (g v).isLt).far
    rw [← e]; exact far _ _ φ hu hv d
  · split
    · obtain ⟨φ, d, e⟩ := (P.cost (g v) v (g v).isLt ‹_› v.isLt).far
      rw [← e, sym]; exact far _ _ φ hv hu d
    · exact Nat.zero_le _

/-! ## The program as a whole -/

theorem lap_le {K : Nat} (hk : k ≤ K) : lap k ≤ lap K := by
  unfold lap; have := Nat.mul_le_mul hk (Nat.succ_le_succ hk); simp only [Nat.succ_eq_add_one] at this; omega
theorem beat_le {K : Nat} (hk : k ≤ K) : beat k ≤ beat K := by
  unfold beat; have := lap_le hk; have := Nat.mul_le_mul hk (Nat.succ_le_succ hk); simp only [Nat.succ_eq_add_one] at this; omega
theorem reach_le {K : Nat} (hk : k ≤ K) : reach k ≤ reach K := by
  unfold reach; have := Nat.mul_le_mul hk (beat_le hk); have := Nat.mul_le_mul hk (Nat.succ_le_succ hk); simp only [Nat.succ_eq_add_one] at this; omega

/-- All loops after the nodes are known take at most so many turns together, for `K` nodes: the shortest paths, the searches, and the answer.  Each
search gives two nodes a partner, so there are at most `K / 2` of them. -/
def work (B : Board) (K : Nat) : Nat := K * (sweep B K + 1) + (K / 2 * (K * reach K) + K) + K

omit good in
theorem work_le {K : Nat} (hk : k ≤ K) : work B k ≤ work B K := by
  have a : k * (sweep B k + 1) ≤ K * (sweep B K + 1) := Nat.mul_le_mul hk (by unfold sweep; omega)
  have b : k / 2 * (k * reach k) ≤ K / 2 * (K * reach K) := Nat.mul_le_mul (Nat.div_le_div_right hk) (Nat.mul_le_mul hk (reach_le hk))
  unfold work; omega

/-- **How many turns the loops take together at most**, if at most `K` detectors fired and `K` is even. -/
def needs (B : Board) (K : Nat) : Nat := B.graph.length * 3 + B.detectors + work B K

/-- **The part after the nodes are known.** -/
theorem rest_right {sure : Bool} {s : Nat} (suits : Suits B) (small : s < 2 ^ B.detectors) (vk : σ.var 5 = k) (nodes : Nodes B s k (σ.word 3))
    (w12 : ∀ e < B.graph.length, σ.word 1 e = B.one e ∧ σ.word 2 e = B.two e) (none : ∀ i, σ.word 8 i = 0 ∧ σ.word 9 i = 0 ∧ σ.word 10 i = 0)
    (few : sure = true → ∃ T, B.graph.syndrome T = s ∧ B.graph.weight T < 8388608)
    (enough : sure = true → work B k ≤ σ.turns) :
    wlp B sure (seqs (cmd.body.drop 6)) (fun τ => ∃ x, B.graph.Best s x ∧ B.graph.observables x = τ.var 0) σ := by
  have hk := nodes.few
  unfold work at enough
  simp only [cmd.body, List.drop]
  refine step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_seqs.2 (part (need := k * (sweep B k + 1))
    (fun τ => Priced B k k (σ.word 3) (τ.word 6) (τ.word 7) (τ.word 8) (τ.word 9) (τ.word 10) (τ.word 11)) (fun _ _ h => h)
    (fun n hn => paths_right suits hk rfl vk rfl vk nodes.low w12 none hn fun τ _ P l => ⟨P, l⟩)
    (fun h => by have := enough h; show _ ≤ σ.turns; omega) fun σ1 s1 P l1 => ?_)))))))
  have x5 : σ1.var 5 = k := (s1.var 5 (by decide)).trans vk
  have l1 : sure = true → σ.turns ≤ σ1.turns + k * (sweep B k + 1) := l1
  have P : Priced B k k (σ.word 3) (σ1.word 6) (σ1.word 7) (σ1.word 8) (σ1.word 9) (σ1.word 10) (σ1.word 11) := P
  refine step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_seqs.2 (part (need := k / 2 * (k * reach k) + k)
    (fun τ => (∀ x < k, τ.word 11 x < k) ∧ (∃ W c h P Y, Rest 8388608 W (prices k (σ1.word 6)) c h P (dest k (τ.word 11)) Y) ∧ ∀ v, dest k (τ.word 11) v ≠ v)
    (fun _ _ h => h)
    (fun n hn => stages_right hk nodes.even prices_sym P.le (Nat.le_refl _) rfl x5 rfl x5 (fun x hx => by show σ1.word 11 x < k; rw [P.mate x hx]; exact hx)
      (fun u v hu hv => by show σ1.word 10 _ < k; rw [P.row u v hu hv]; split <;> omega) ⟨_, P.rest⟩ hn fun τ _ low R moved l => ⟨⟨low, R, moved⟩, l⟩)
    (fun h => by have := enough h; have := l1 h; show _ ≤ σ1.turns; omega) fun σ2 s2 ⟨low, ⟨W, c, h, P', Y, R⟩, moved⟩ l2 => ?_)))))))
  have x5 : σ2.var 5 = k := (s2.var 5 (by decide)).trans x5
  have l2 : sure = true → σ1.turns ≤ σ2.turns + (k / 2 * (k * reach k) + k) := l2
  have w6 : σ2.word 6 = σ1.word 6 := s2.word 6 (by decide)
  have w7 : σ2.word 7 = σ1.word 7 := s2.word 7 (by decide)
  rw [← w6] at R
  rw [← w6, ← w7] at P
  have least {y : Choice} (same : B.graph.syndrome y = s) := bound suits.pairs nodes P R moved same
  refine step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_seqs.2
    (answer_right (M := dest k (σ2.word 11)) hk R.row.twice moved (fun v => (dest_low low v).symm) nodes.one (fun u v uv hv => P.cost u v (by omega) uv hv) rfl x5 rfl rfl
      (fun h v => ?_) (fun h => ?_) fun τ x odd' le obs => step_one.2 (step_set.2 ?_))))))))))
  · obtain ⟨T, same, light⟩ := few h
    have := least same
    have two := two_le_total (φ := fun v => (prices k (σ2.word 6) v (dest k (σ2.word 11) v) : Int)) (fun _ => Int.natCast_nonneg _) (moved v).symm
    simp only [R.row.twice, prices_sym (dest k (σ2.word 11) v) v] at two
    show prices k (σ2.word 6) v (dest k (σ2.word 11) v) < _
    omega
  · have := enough h; have := l1 h; have := l2 h
    show k ≤ σ2.turns; omega
  · have sees (v : Nat) (hv : v ≤ B.detectors) : B.net.sees x v = odd B s v := by
      have a := odd' v hv; have b := nodes.all v hv
      have : B.net.sees x v = true ↔ odd B s v = true := a.trans (Iff.trans ⟨fun ⟨i, e⟩ => ⟨i, i.isLt, e⟩, fun ⟨i, hi, e⟩ => ⟨⟨i, hi⟩, e⟩⟩ b.symm)
      cases p : B.net.sees x v <;> cases q : odd B s v <;> simp_all
    refine ⟨x, ⟨syndrome_odd suits.pairs small sees, fun y same => ?_⟩, obs⟩
    have := least same
    have le : (2 * B.graph.weight x : Int) ≤ total fun v => (prices k (σ2.word 6) v (dest k (σ2.word 11) v) : Int) := le
    omega

/-- How many detectors fired. -/
def ones (B : Board) (s : Nat) : Nat := tot B.detectors fun v => (s.testBit v).toNat

/-- **The whole program**, for a graph with at most two ends at each edge.  With each answer there are edges with this syndrome that flip just these
observables, and no edges with this syndrome are lighter.  With `sure` there is an answer: at most `K` detectors fired, and some correction is lighter
than 2²³.  `K` is even and at most 64. -/
theorem right {sure : Bool} {s turns K : Nat} (most : K ≤ 64) (pair : K % 2 = 0) (suits : Suits B) (small : s < 2 ^ B.detectors)
    (few : sure = true → ones B s ≤ K ∧ ∃ T, B.graph.syndrome T = s ∧ B.graph.weight T < 8388608) (enough : sure = true → needs B K ≤ turns) :
    wlp B sure cmd (fun τ => ∃ x, B.graph.Best s x ∧ B.graph.observables x = τ.var 0) (start s turns) := by
  unfold needs at enough
  have bits : (start s turns).bit 0 = s.testBit := funext fun i => by simp [start]
  refine step_seqs.2 (step_set.2 (step_seqs.2 (part (need := B.graph.length * 3) (fun τ => ∀ e < B.graph.length, τ.word 1 e = B.one e ∧ τ.word 2 e = B.two e)
    (fun _ _ h => h) (fun n hn => ends_right suits rfl hn fun τ _ w l => ⟨w, l⟩) (fun h => by have := enough h; show _ ≤ turns; omega) fun σ1 s1 w12 l1 => ?_)))
  have l1 : sure = true → turns ≤ σ1.turns + B.graph.length * 3 := l1
  have b0 : σ1.bit 0 = s.testBit := (s1.bit 0 (by decide)).trans bits
  refine step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_seqs.2 (fired_right suits rfl rfl (fun h => ?_)
    (fun h => by have := enough h; have := l1 h; show _ ≤ σ1.turns; omega) fun σ2 s2 L k64 l2 => ?_)))))
  · show (tot B.detectors fun v => (σ1.bit 0 v).toNat) ≤ 64
    rw [b0]; exact Nat.le_trans (few h).1 most
  have L : Listed s.testBit B.detectors (σ2.var 5) (σ2.word 3) := by rw [← b0]; exact L
  have l2 : sure = true → σ1.turns ≤ σ2.turns + B.detectors := l2
  have w12 : ∀ e < B.graph.length, σ2.word 1 e = B.one e ∧ σ2.word 2 e = B.two e := by
    rw [s2.word 1 (by decide), s2.word 2 (by decide)]; exact w12
  have none (i : Nat) : σ2.word 8 i = 0 ∧ σ2.word 9 i = 0 ∧ σ2.word 10 i = 0 := by
    rw [s2.word 8 (by decide), s2.word 9 (by decide), s2.word 10 (by decide)]
    show σ1.word 8 i = 0 ∧ σ1.word 9 i = 0 ∧ σ1.word 10 i = 0
    rw [s1.word 8 (by decide), s1.word 9 (by decide), s1.word 10 (by decide)]; exact ⟨rfl, rfl, rfl⟩
  have val : (Val.op .and (.var 5) (.num 1)).val B σ2 = σ2.var 5 % 2 := by
    show Op.eval .and (σ2.var 5) 1 = _
    rw [op_and, Nat.and_one_is_mod]
  have fired : sure = true → σ2.var 5 ≤ K := fun h => by rw [L.count]; exact (few h).1
  have turns' {n : Nat} (le : sure = true → n ≤ K) (h : sure = true) : work B n ≤ σ2.turns := by
    have := enough h; have := l1 h; have := l2 h; have := work_le (B := B) (le h); omega
  refine step_seqs.2 (step_ite.2 ⟨fun is => ?_, fun even => ?_⟩)
  · rw [val] at is
    have is : σ2.var 5 % 2 = 1 := by omega
    have next : (σ2.var 5 + 1) % size = σ2.var 5 + 1 := Nat.mod_eq_of_lt (by rw [show size = 4294967296 from rfl]; omega)
    refine step_seqs.2 (step_check_if.2 ⟨fun _ => yes.2 (show σ2.var 5 < 64 by omega), fun _ => step_seqs.2 (step_word.2 (step_one.2 (step_set.2 ?_)))⟩)
    refine rest_right (k := σ2.var 5 + 1) suits small ?_ (Nodes.rim L k64 is fun i => ?_) w12 none (fun h => (few h).2)
      (turns' fun h => by have := fired h; omega)
    · show Op.eval .add (σ2.var 5) 1 = _
      rw [op_add]; exact next
    · show put σ2.word 3 (σ2.var 5) B.detectors 3 i = _
      simp only [put, true_and]
  · rw [val] at even
    exact step_skip.2 (rest_right (k := σ2.var 5) suits small rfl (Nodes.of L k64 even) w12 none (fun h => (few h).2) (turns' fired))

end Blossom
end DecoderProof.IR.Named
