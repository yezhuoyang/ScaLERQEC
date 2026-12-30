import DecoderProof.ColorSums
/-!
# The decoder for color codes: what holds after it

For each of the three colors, a lightest set of edges in the first layer, and then a lightest set in the second layer, where the nodes of the first set are
turned over.  The answer is that of a color whose second set is not heavier than that of any color (`Chosen`).
-/
namespace DecoderProof.IR.Named
open Net Rows

namespace Color
variable [Limits] {B : Board} [good : B.Good] {σ : State} {Q : State → Prop}
open Blossom

/-- `E` is a lightest set of edges for the first layer of the color `a`, and `V` one for the second layer, after `E`. -/
structure Found (B : Board) (s a : Nat) (E V : Choice) : Prop where
  first : B.graph.Best (part B 0 a s) E
  second : B.graph.Best (part B 1 a s ^^^ pairs B E) V

/-- `w` and `c` are the weight and the flips of a lightest second set for the first `n` colors. -/
def Chosen (B : Board) (s n w c : Nat) : Prop := ∃ E V : Nat → Choice, (∀ a < n, Found B s a (E a) (V a)) ∧
  ∃ a < n, w = B.graph.weight (V a) ∧ c = B.graph.observables (V a) ∧ ∀ b < n, B.graph.weight (V a) ≤ B.graph.weight (V b)

omit [Limits] good in
/-- One more color. -/
theorem Chosen.next {s n w c : Nat} {E V : Choice} (h : n = 0 ∨ Chosen B s n w c) (new : Found B s n E V) (lt : n = 0 → B.graph.weight V < w) :
    Chosen B s (n + 1) (if B.graph.weight V < w then B.graph.weight V else w) (if B.graph.weight V < w then B.graph.observables V else c) := by
  rcases h with z | ⟨F, W, found, a, ha, ew, ec, least⟩
  · subst z
    rw [if_pos (lt rfl), if_pos (lt rfl)]
    refine ⟨fun _ => E, fun _ => V, fun a ha => ?_, 0, Nat.zero_lt_one, rfl, rfl, fun _ _ => Nat.le_refl _⟩
    obtain rfl : a = 0 := by omega
    exact new
  · have old {b : Nat} (hb : b < n) : (if b = n then V else W b) = W b := if_neg (Nat.ne_of_lt hb)
    refine ⟨fun b => if b = n then E else F b, fun b => if b = n then V else W b, fun b hb => ?_, ?_⟩
    · by_cases e : b = n
      · subst e; simp only [if_true]; exact new
      · simp only [if_neg e]; exact found b (by omega)
    · by_cases l : B.graph.weight V < w
      · have new : (if n = n then V else W n) = V := if_pos rfl
        rw [if_pos l, if_pos l]
        refine ⟨n, Nat.lt_succ_self n, congrArg _ new.symm, congrArg _ new.symm, fun b hb => ?_⟩
        show B.graph.weight (if n = n then V else W n) ≤ B.graph.weight (if b = n then V else W b)
        rw [new]
        by_cases e : b = n
        · rw [if_pos e]; exact Nat.le_refl _
        · rw [if_neg e]; have := least b (by omega); omega
      · rw [if_neg l, if_neg l]
        refine ⟨a, by omega, ew.trans (congrArg _ (old ha).symm), ec.trans (congrArg _ (old ha).symm), fun b hb => ?_⟩
        show B.graph.weight (if a = n then V else W a) ≤ B.graph.weight (if b = n then V else W b)
        rw [old ha]
        by_cases e : b = n
        · rw [if_pos e]; omega
        · rw [if_neg e]; exact least b (by omega)

/-- What is asked of one matching, so that it has an answer: at most `K` nodes fired, and some set of edges for them is lighter than `long`. -/
def Fit (B : Board) (K t : Nat) : Prop := ones B t ≤ K ∧ ∃ T, B.graph.syndrome T = t ∧ B.graph.weight T < long

/-- The same for all six matchings, and all weights are positive. -/
structure Fits (B : Board) (K s : Nat) : Prop where
  pos : ∀ e < B.graph.length, 0 < B.weight e
  first : ∀ a < 3, Fit B K (part B 0 a s)
  second : ∀ a < 3, ∀ E, B.graph.Best (part B 0 a s) E → Fit B K (part B 1 a s ^^^ pairs B E)

/-! ## One matching -/

theorem matching_right {sure : Bool} {K t : Nat} (suits : Suits B) (even : K % 2 = 0) (most : K ≤ cap) (few : sure = true → ones B t ≤ K) :
    Counted B sure (B.detectors + work B K) (fun σ => (Given t (inner.sees σ)) ∧ Blossom.Ends B σ) matching
      fun σ => ∃ k, (sure = true → k ≤ K) ∧ (Listing B t k (inner.sees σ) ∧ Costs B k k (inner.sees σ) ∧ Matched k k (inner.sees σ)) := by
  have all : Counted B sure (B.detectors + work B K) (Also (Given t) (Blossom.Ends B)) (part_2 ++ part_3 ++ part_4)
      fun σ => ∃ k, (sure = true → k ≤ K) ∧ (Listing B t k σ ∧ Costs B k k σ ∧ Matched k k σ) := by
    rw [List.append_assoc]
    refine Counted.weaken (m := B.detectors + work B K) (Counted.seq (counted_2 t suits even most few) (Counted.some fun k le =>
      Counted.weaken (Counted.seq (counted_3 t suits) (counted_4 t)) (fun _ h => h) (fun _ h => ⟨k, le, h⟩) fun y =>
        Nat.le_trans ?_ (work_le (B := B) (le y)))) (fun _ h => h) (fun _ h => h) fun _ => Nat.le_refl _
    unfold work; exact Nat.le_add_right _ _
  exact Counted.renamed inner all

/-- The set of edges of all pairs is a lightest one. -/
theorem best {t k : Nat} (suits : Suits B) (small : t < 2 ^ B.detectors) (L : Listing B t k σ) (C : Costs B k k σ) (M : Matched k k σ) {x : Choice}
    (odd' : ∀ v ≤ B.detectors, B.net.sees x v = true ↔ ∃ i : Fin k, σ.word 3 i = v)
    (le : (2 * B.graph.weight x : Int) ≤ total fun v => (prices k (σ.word 6) v (dest k (σ.word 11) v) : Int)) :
    B.graph.Best t x ∧ (2 * B.graph.weight x : Int) = total fun v => (prices k (σ.word 6) v (dest k (σ.word 11) v) : Int) := by
  obtain ⟨vk, nodes⟩ := L
  obtain ⟨low, _, ⟨Y, R⟩, moved⟩ := M
  have moved (v : Fin k) : dest k (σ.word 11) v ≠ v := moved v v.isLt
  have least {y : Choice} (same : B.graph.syndrome y = t) := bound suits.pairs nodes (fun u v uv hv => C u v (by fit) uv hv) R moved same
  have sees (v : Nat) (hv : v ≤ B.detectors) : B.net.sees x v = odd B t v := by
    have a := odd' v hv; have b := nodes.all v hv
    have : B.net.sees x v = true ↔ odd B t v = true := a.trans (Iff.trans ⟨fun ⟨i, e⟩ => ⟨i, i.isLt, e⟩, fun ⟨i, hi, e⟩ => ⟨⟨i, hi⟩, e⟩⟩ b.symm)
    cases p : B.net.sees x v <;> cases q : odd B t v <;> simp_all
  have same := syndrome_odd suits.pairs small sees
  refine ⟨⟨same, fun y same => ?_⟩, Int.le_antisymm le (least same)⟩
  have := least same
  omega

/-- If some set is lighter than `long`, each pair costs less. -/
theorem cheap {t k : Nat} (suits : Suits B) (L : Listing B t k σ) (C : Costs B k k σ) (M : Matched k k σ) (light : ∃ T, B.graph.syndrome T = t ∧ B.graph.weight T < long) (v : Fin k) :
    prices k (σ.word 6) v (dest k (σ.word 11) v) < long := by
  obtain ⟨vk, nodes⟩ := L
  obtain ⟨low, _, ⟨Y, R⟩, moved⟩ := M
  have moved (v : Fin k) : dest k (σ.word 11) v ≠ v := moved v v.isLt
  obtain ⟨T, same, few⟩ := light
  have := bound suits.pairs nodes (fun u v uv hv => C u v (by fit) uv hv) R moved same
  have two := two_le_total (φ := fun v => (prices k (σ.word 6) v (dest k (σ.word 11) v) : Int)) (fun _ => Int.natCast_nonneg _) (moved v).symm
  simp only [R.row.twice, prices_sym (dest k (σ.word 11) v) v] at two
  omega

/-- **The first layer**: `used` is a lightest set of edges. -/
theorem first_right {sure : Bool} {t k : Nat} (suits : Suits B) (small : t < 2 ^ B.detectors)
    (light : sure = true → (∃ T, B.graph.syndrome T = t ∧ B.graph.weight T < long) ∧ ∀ e < B.graph.length, 0 < B.weight e) :
    Counted B sure (k * (trip B + 1)) (fun σ => (Listing B t k (inner.sees σ) ∧ Costs B k k (inner.sees σ) ∧ Matched k k (inner.sees σ)) ∧ Blossom.Ends B σ ∧
      ∀ e < B.graph.length, σ.bit 16 e = false) first fun σ => B.graph.Best t (σ.bit 16) := by
  intro σ ⟨⟨L, C, M⟩, ends, dark⟩ enough
  have nodes := L.2
  obtain ⟨Y, R⟩ := M.2.2.1
  refine step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_one.2 (walks_right (k := k) (M := dest k (σ.word 11)) (node := σ.word 3) suits nodes.few
    R.row.twice (fun v => M.2.2.2 v v.isLt) (fun v => (dest_low M.1 v).symm) (fun _ _ => rfl) nodes.low nodes.one ends (fun u v uv hv => C u v (by fit) uv hv) rfl L.1 rfl dark
      (fun s v => cheap suits L C M (light s).1 v) (fun s => (light s).2) enough fun τ _ odd le l => ⟨(best suits small L C M odd le).1, l⟩)))))))

/-- **The second layer**: `w` and `c` are what a lightest set weighs and flips. -/
theorem second_right {sure : Bool} {t k : Nat} (suits : Suits B) (small : t < 2 ^ B.detectors) (light : sure = true → ∃ T, B.graph.syndrome T = t ∧ B.graph.weight T < long)
    {w c : Nat} :
    Counted B sure k (fun σ => (Listing B t k (inner.sees σ) ∧ Costs B k k (inner.sees σ) ∧ Matched k k (inner.sees σ)) ∧ σ.var 13 = w ∧ σ.var 14 = c) second
      fun σ => ∃ V, B.graph.Best t V ∧ B.graph.weight V < 4294967295 ∧ σ.var 13 = (if B.graph.weight V < w then B.graph.weight V else w) ∧
        σ.var 14 = if B.graph.weight V < w then B.graph.observables V else c := by
  intro σ ⟨⟨L, C, M⟩, vw, vc⟩ enough
  have := bounds
  have nodes := L.2
  obtain ⟨Y, R⟩ := M.2.2.1
  refine step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_seqs.2 (sums_right (k := k) (M := dest k (σ.word 11))
    (node := σ.word 3) nodes.few R.row.twice (fun v => M.2.2.2 v v.isLt) (fun v => (dest_low M.1 v).symm) nodes.one (fun u v uv hv => C u v (by fit) uv hv) rfl L.1 rfl rfl rfl
      (fun s v => cheap suits L C M (light s) v) enough fun τ same x odd le sum few obs l => ?_)))))))))))
  obtain ⟨b, eq⟩ := best suits small L C M odd le
  have sum : (total fun v => (prices k (σ.word 6) v (dest k (σ.word 11) v) : Int)) = 2 * τ.var 172 := sum
  have eq : (2 * B.graph.weight x : Int) = total fun v => (prices k (σ.word 6) v (dest k (σ.word 11) v) : Int) := eq
  have weight : τ.var 172 = B.graph.weight x := by omega
  have v5 : τ.var 13 = w := (same.var 13 (by free)).trans vw
  have v6 : τ.var 14 = c := (same.var 14 (by free)).trans vc
  have l : sure = true → σ.turns ≤ τ.turns + k := l
  have test : (Val.op .ltu (.var 172) (.var 13)).val B τ = if B.graph.weight x < w then 1 else 0 := by
    show (if τ.var 172 < τ.var 13 then 1 else 0) = _
    rw [weight, v5]
  refine step_one.2 (step_ite.2 ⟨fun lt => ?_, fun ge => step_skip.2 ⟨⟨x, b, by omega, ?_, ?_⟩, l⟩⟩)
  · rw [test, yes] at lt
    refine step_seqs.2 (step_set.2 (step_one.2 (step_set.2 ⟨⟨x, b, by omega, ?_, ?_⟩, l⟩)))
    · rw [if_pos lt]; exact weight
    · rw [if_pos lt]; exact obs.symm
  · rw [test, no] at ge; rw [if_neg ge, v5]
  · rw [test, no] at ge; rw [if_neg ge, v6]

/-! ## Both layers, and all colors -/

/-- A layer takes at most so many turns. -/
def layer (B : Board) (K : Nat) : Nat := ready B + (B.detectors + work B K) + K * (trip B + 1)

omit [Limits] good in
theorem pairs_none {x : Choice} (h : ∀ e < B.graph.length, x e = false) : pairs B x = 0 := by
  refine Nat.eq_of_testBit_eq fun v => ?_
  rw [pairs_bit, Nat.zero_testBit, (par_congr fun e he => by rw [h e he, Bool.false_and]).trans par_false, Bool.and_false]

omit [Limits] good in
theorem part_low {l a s : Nat} : part B l a s < 2 ^ B.detectors := low fun v hv => by rw [part_bit, decide_eq_false (Nat.not_lt.2 hv), Bool.false_and]
omit [Limits] good in
theorem pairs_low {x : Choice} : pairs B x < 2 ^ B.detectors := low fun v hv => by rw [pairs_bit, decide_eq_false (Nat.not_lt.2 hv), Bool.false_and]

/-- What holds before the layer `l` of the color `a`. -/
def At (B : Board) (s a l : Nat) (σ : State) : Prop := (∀ v, B.detectors ≤ v → σ.bit 15 v = false) ∧
  ((l = 0 ∧ ∀ e < B.graph.length, σ.bit 16 e = false) ∨ (l = 1 ∧ B.graph.Best (part B 0 a s) (σ.bit 16))) ∧
  ((a = 0 ∧ σ.var 13 = 4294967295) ∨ Chosen B s a (σ.var 13) (σ.var 14))

/-- What holds after both layers of the color `a`. -/
def Done (B : Board) (s a : Nat) (σ : State) : Prop := (∀ v, B.detectors ≤ v → σ.bit 15 v = false) ∧ Chosen B s (a + 1) (σ.var 13) (σ.var 14)

theorem layers_right {sure : Bool} {K s a : Nat} (suits : Suits B) (even : K % 2 = 0) (most : K ≤ cap) (fits : sure = true → Fits B K s) (ha : a < 3)
    (zero : σ.var 19 = 0) (va : σ.var 15 = a) (b : σ.bit 17 = s.testBit) (ends : Blossom.Ends B σ) (at' : At B s a 0 σ) (enough : sure = true → 2 * (layer B K + 1) ≤ σ.turns)
    (h : ∀ τ, But layers.writes σ τ → Done B s a τ → (sure = true → σ.turns ≤ τ.turns + 2 * (layer B K + 1)) → Q τ) : wlp B sure layers Q σ := by
  refine times (n := 2) (fun l τ => (l < 2 ∧ At B s a l τ) ∨ (l = 2 ∧ Done B s a τ)) (layer B K) (fun _ => rfl) zero (.inl ⟨by decide, at'⟩) enough
    (fun l τ hl same eq inv more => ?_) fun τ same inv left => h τ same (inv.elim (fun h => absurd h.1 (Nat.lt_irrefl _)) (·.2)) left
  obtain ⟨beyond, used, so⟩ := (inv.resolve_right fun h => absurd h.1 (Nat.ne_of_lt hl)).2
  have va : τ.var 15 = a := (same.var 15 (by free)).trans va
  have b : τ.bit 17 = s.testBit := (same.bit 17 (by free)).trans b
  have ends : Blossom.Ends B τ := fun e he => by rw [same.word 1 (by free), same.word 2 (by free)]; exact ends e he
  unfold layer at *
  generalize ht : part B l a s ^^^ pairs B (τ.bit 16) = t
  have small : t < 2 ^ B.detectors := ht ▸ Nat.xor_lt_two_pow part_low pairs_low
  have fit' : sure = true → Fit B K t := fun y => by
    rcases used with ⟨z, none⟩ | ⟨z, best⟩
    · rw [← ht, z, pairs_none none, Nat.xor_zero]; exact (fits y).first a ha
    · rw [← ht, z]; exact (fits y).second a ha _ best
  show wlp B sure (seqs (nodes ++ matching ++ _)) _ τ
  rw [List.append_assoc]
  refine wlp_seqs.2 (wlp_mono (fun τ1 ⟨⟨given, l1⟩, s1⟩ => ?_) (wlp_frame (nodes_right (sure := sure) (s := s) suits hl ha τ ⟨eq, va, b, beyond⟩ fun y => by have := more y; omega)))
  have given : Given (part B l a s ^^^ pairs B (τ1.bit 16)) (inner.sees τ1) := given
  rw [s1.bit 16 (by free), ht] at given
  have ends1 : Blossom.Ends B τ1 := fun e he => by rw [s1.word 1 (by free), s1.word 2 (by free)]; exact ends e he
  refine wlp_seqs.2 (wlp_mono (fun τ2 ⟨⟨⟨k, le, matched⟩, l2⟩, s2⟩ => ?_) (wlp_frame (matching_right (sure := sure) suits even most (fun y => (fit' y).1) τ1 ⟨given, ends1⟩
    fun y => by have := more y; have := l1 y; omega)))
  have ends2 : Blossom.Ends B τ2 := fun e he => by rw [s2.word 1 (by free), s2.word 2 (by free)]; exact ends1 e he
  have b16 : τ2.bit 16 = τ.bit 16 := (s2.bit 16 (by free)).trans (s1.bit 16 (by free))
  have b15 : ∀ v, B.detectors ≤ v → τ2.bit 15 v = false := fun v hv => by
    rw [s2.bit 15 (by free)]
    show (inner.sees τ1).bit 0 v = _
    rw [given.1]; exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le small (Nat.pow_le_pow_right (by decide) hv))
  have v5 : τ2.var 13 = τ.var 13 := (s2.var 13 (by free)).trans (s1.var 13 (by free))
  have v6 : τ2.var 14 = τ.var 14 := (s2.var 14 (by free)).trans (s1.var 14 (by free))
  have v11 : τ2.var 19 = l := (s2.var 19 (by free)).trans ((s1.var 19 (by free)).trans eq)
  have cost : sure = true → k ≤ K ∧ k * (trip B + 1) ≤ K * (trip B + 1) := fun y => ⟨le y, Nat.mul_le_mul_right _ (le y)⟩
  have test : (Val.op .ltu (.var 19) (.num 1)).val B τ2 = if l < 1 then 1 else 0 := by
    show (if τ2.var 19 < 1 then 1 else 0) = _
    rw [v11]
  have next (υ : State) (e : υ.var 19 = l) : (Val.op .add (.var 19) (.num 1)).val B υ = l + 1 := by
    show Op.eval .add (υ.var 19) 1 = _
    rw [op_add, e]; exact Nat.mod_eq_of_lt (by rw [show size = 4294967296 from rfl]; omega)
  refine step_seqs.2 (step_ite.2 ⟨fun lt => ?_, fun ge => ?_⟩)
  · rw [test, yes] at lt
    obtain rfl : l = 0 := by omega
    have none := (used.resolve_right fun h => absurd h.1 (by decide)).2
    have z : t = part B 0 a s := by rw [← ht, pairs_none none, Nat.xor_zero]
    refine wlp_mono (fun τ3 ⟨⟨best, l3⟩, s3⟩ => step_one.2 (step_set.2 ⟨?_, .inl ⟨by decide, ?_, .inr ⟨rfl, ?_⟩, ?_⟩, fun y => ?_⟩))
      (wlp_frame (first_right (sure := sure) suits small (fun y => ⟨(fit' y).2, (fits y).pos⟩) τ2 ⟨matched, ends2, fun e he => by rw [b16]; exact none e he⟩
        fun y => by have := more y; have := l1 y; have := l2 y; have := cost y; omega))
    · show (Val.op .add (.var 19) (.num 1)).val B τ3 = _
      exact next τ3 ((s3.var 19 (by free)).trans v11)
    · show ∀ v, B.detectors ≤ v → τ3.bit 15 v = false
      rw [s3.bit 15 (by free)]; exact b15
    · rw [← z]; exact best
    · show (a = 0 ∧ τ3.var 13 = _) ∨ Chosen B s a (τ3.var 13) (τ3.var 14)
      rw [s3.var 13 (by free), s3.var 14 (by free), v5, v6]; exact so
    · have := l1 y; have := l2 y; have := l3 y; have := cost y
      show τ.turns ≤ τ3.turns + _; omega
  · rw [test, no] at ge
    obtain rfl : l = 1 := by omega
    have first := (used.resolve_left fun h => absurd h.1 (by decide)).2
    refine wlp_mono (fun τ3 ⟨⟨⟨V, best, few, e5, e6⟩, l3⟩, s3⟩ => step_one.2 (step_set.2 ⟨?_, .inr ⟨rfl, ?_, ?_⟩, fun y => ?_⟩))
      (wlp_frame (second_right (sure := sure) suits small (fun y => (fit' y).2) τ2 ⟨matched, rfl, rfl⟩ fun y => by have := more y; have := l1 y; have := l2 y; have := cost y; have := le y; have : K ≤ K * (trip B + 1) := Nat.le_mul_of_pos_right _ (Nat.succ_pos _); omega))
    · show (Val.op .add (.var 19) (.num 1)).val B τ3 = _
      exact next τ3 ((s3.var 19 (by free)).trans v11)
    · show ∀ v, B.detectors ≤ v → τ3.bit 15 v = false
      rw [s3.bit 15 (by free)]; exact b15
    · show Chosen B s (a + 1) (τ3.var 13) (τ3.var 14)
      rw [e5, e6, v5, v6]
      refine Chosen.next (so.imp (·.1) id) ⟨first, by rw [ht]; exact best⟩ fun z => ?_
      rcases so with ⟨_, w⟩ | ⟨_, _, _, i, hi, _⟩
      · rw [w]; exact few
      · omega
    · have := l1 y; have := l2 y; have := l3 y; have := cost y; have := le y
      have : K ≤ K * (trip B + 1) := Nat.le_mul_of_pos_right _ (Nat.succ_pos _)
      show τ.turns ≤ τ3.turns + _; omega

/-- **How many turns all loops take together at most**, if at most `K` nodes fired in each matching. -/
def needs (B : Board) (K : Nat) : Nat := B.graph.length * 3 + B.detectors + 3 * (B.graph.length + 2 * (layer B K + 1) + 1)

/-- Given: `s` is the syndrome, and no node is in `fire` and `at`. -/
def Start (s : Nat) (σ : State) : Prop := σ.bit 0 = s.testBit ∧ (∀ v, σ.bit 15 v = false) ∧ ∀ v, σ.bit 17 v = false

/-- **What the decoder does.**  With `sure`: if all six matchings fit, no check fails, and the turns are enough. -/
theorem right {sure : Bool} {K s : Nat} (suits : Suits B) (even : K % 2 = 0) (most : K ≤ cap) (fits : sure = true → Fits B K (stands s B.detectors)) :
    Counted B sure (needs B K) (Start s) cmd.body fun σ => ∃ w, Chosen B (stands s B.detectors) 3 w (σ.var 0) := by
  intro σ ⟨b, dark, free⟩ enough
  unfold needs at *
  refine step_seqs.2 (step_set.2 (step_seqs.2 (Named.part (need := B.graph.length * 3) (Blossom.Ends B) (fun _ _ h => h) (fun n hn => ends_right suits rfl hn fun τ _ w l => ⟨w, l⟩)
    (fun y => by have := enough y; show _ ≤ σ.turns; omega) fun τ0 s0 ends0 l0 => ?_)))
  have l0 : sure = true → σ.turns ≤ τ0.turns + B.graph.length * 3 := l0
  refine step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_seqs.2 (spots_right suits rfl rfl rfl (fun y => by have := enough y; have := l0 y; show _ ≤ τ0.turns; omega) fun τ s1 all l1 => ?_)))))))
  have l1 : sure = true → σ.turns ≤ τ.turns + (B.graph.length * 3 + B.detectors) := fun y => by have := l0 y; have l1 : τ0.turns ≤ τ.turns + _ := l1 y; omega
  have ends : Blossom.Ends B τ := fun e he => by rw [s1.word 1 (by free), s1.word 2 (by free)]; exact ends0 e he
  have b1 : τ.bit 17 = (stands s B.detectors).testBit := funext fun v => by
    rw [stands_bit]
    refine (all v).trans ?_
    show (if v < B.detectors then (τ0.bit 0 (v / 8) && _) else τ0.bit 17 v) = _
    by_cases q : v < B.detectors
    · have z : τ0.bit 0 = s.testBit := (s0.bit 0 (by free)).trans b
      rw [if_pos q, decide_eq_true q, Bool.true_and, z]; rfl
    · rw [if_neg q, decide_eq_false q, Bool.false_and]; exact (congrFun (s0.bit 17 (by free)) v).trans (free v)
  have n1 : ∀ v, τ.bit 15 v = false := fun v => by rw [s1.bit 15 (by free)]; exact (congrFun (s0.bit 15 (by free)) v).trans (dark v)
  generalize stands s B.detectors = s at *
  refine step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_seqs.2 (times (n := 3)
    (fun a τ => (∀ v, B.detectors ≤ v → τ.bit 15 v = false) ∧ ((a = 0 ∧ τ.var 13 = 4294967295) ∨ Chosen B s a (τ.var 13) (τ.var 14)))
    (B.graph.length + 2 * (layer B K + 1)) (fun _ => rfl) rfl ⟨fun v _ => n1 v, .inl ⟨rfl, rfl⟩⟩ (fun y => by have := enough y; have := l1 y; show _ ≤ τ.turns; omega)
    (fun a υ ha same eq ⟨beyond, so⟩ more => ?_) fun υ same ⟨_, so⟩ l2 => step_one.2 (step_set.2 ⟨⟨υ.var 13, ?_⟩, fun y => ?_⟩))))))))
  · have ends : Blossom.Ends B υ := fun e he => by rw [same.word 1 (by free), same.word 2 (by free)]; exact ends e he
    have b2 : υ.bit 17 = s.testBit := (same.bit 17 (by free)).trans b1
    refine step_seqs.2 (step_set.2 (step_seqs.2 (wipe_right suits rfl (fun y => by have := more y; show _ ≤ υ.turns; omega) fun υ1 s2 clean l2 => step_seqs.2 (step_set.2 (step_seqs.2 
      (layers_right (K := K) (s := s) (a := a) suits even most fits ha rfl ?_ ?_ ?_ ⟨?_, .inl ⟨rfl, clean⟩, ?_⟩ (fun y => ?_) fun υ2 s3 ⟨beyond, chosen⟩ l3 =>
        step_one.2 (step_set.2 ⟨?_, ⟨beyond, .inr chosen⟩, fun y => ?_⟩)))))))
    · exact (s2.var 15 (by free)).trans eq
    · exact (s2.bit 17 (by free)).trans b2
    · intro e he; show υ1.word 1 e = _ ∧ υ1.word 2 e = _; rw [s2.word 1 (by free), s2.word 2 (by free)]; exact ends e he
    · show ∀ v, B.detectors ≤ v → υ1.bit 15 v = false
      rw [s2.bit 15 (by free)]; exact beyond
    · show (a = 0 ∧ υ1.var 13 = _) ∨ Chosen B s a (υ1.var 13) (υ1.var 14)
      rw [s2.var 13 (by free), s2.var 14 (by free)]; exact so
    · have := more y; have l2 : υ.turns ≤ υ1.turns + _ := l2 y; show _ ≤ υ1.turns; omega
    · have e : υ2.var 15 = a := (s3.var 15 (by free)).trans ((s2.var 15 (by free)).trans eq)
      show Op.eval .add (υ2.var 15) 1 = _
      rw [op_add, e]; exact Nat.mod_eq_of_lt (by rw [show size = 4294967296 from rfl]; omega)
    · have l2 : υ.turns ≤ υ1.turns + _ := l2 y; have l3 : υ1.turns ≤ υ2.turns + _ := l3 y
      show υ.turns ≤ υ2.turns + _; omega
  · exact so.resolve_left fun h => absurd h.1 (by decide)
  · have := l1 y; have l2 : τ.turns ≤ υ.turns + _ := l2 y
    show σ.turns ≤ υ.turns + _; omega

end Color
end DecoderProof.IR.Named
