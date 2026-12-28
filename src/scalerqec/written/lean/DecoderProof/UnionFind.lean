import DecoderProof.UnionFindGrow
import DecoderProof.UnionFindPeel
import DecoderProof.Promised
/-!
# Union-find corrects all errors below half of the distance

`right` is about the program with names, for enough turns.  `enough` says that the limits in the text are enough.  `corrects` puts both
together, for the instructions that run.
-/
namespace DecoderProof.IR.Named.UnionFind
open Net
variable {B : Board} [good : B.Good] {σ : State} {Q : State → Prop}
set_option linter.unusedSectionVars false

theorem count_le {F F₀ : Choice} (sub : ∀ e < B.graph.length, F e = true → F₀ e = true) : count B F ≤ count B F₀ := tot_le_tot fun e he => by
  cases q : F e with
  | false => exact Nat.zero_le _
  | true => rw [sub e he q]; exact Nat.le_refl _

theorem count_edges {F : Choice} : count B F ≤ B.graph.length := by
  have (m : Nat) : (tot m fun e => (F e).toNat) ≤ m := by
    induction m with
    | zero => exact Nat.le_refl _
    | succ m ih => rw [tot]; have := Bool.toNat_le (F m); omega
  exact this _

theorem peel_right (fits : Fits B) {s : Nat → Bool} {F : Choice} {rest : Nat} (first : Peeled B s F F (σ.var 2) σ.word (σ.bit 0) (σ.bit 9))
    (few : count B F ≤ B.detectors) (zero : σ.var 26 = 0) (w12 : ∀ e < B.graph.length, σ.word 1 e = B.one e ∧ σ.word 2 e = B.two e)
    (enough : rest + B.detectors + (wide B + 1) * count B F ≤ σ.turns)
    (h : ∀ τ, But peel.writes σ τ → ∀ F', Peeled B s F F' (τ.var 2) τ.word (τ.bit 0) (τ.bit 9) → (∀ u < B.detectors, B.net.degree F' u ≠ 1) →
      rest ≤ τ.turns → Q τ) : wlp B true peel Q σ := by
  refine counts (n := B.detectors) (fun d τ => ∃ F', Peeled B s F F' (τ.var 2) τ.word (τ.bit 0) (τ.bit 9) ∧ (∀ u < d, B.net.degree F' u ≠ 1) ∧
      rest + (B.detectors - d) + (wide B + 1) * count B F' ≤ τ.turns) rfl zero ⟨F, first, (fun _ h => absurd h (Nat.not_lt_zero _)), enough⟩
    (fun d τ hd same eq ⟨F', pe, bare, left⟩ => ⟨by omega, ?_⟩) fun τ same ⟨F', pe, bare, left⟩ => h τ same F' pe bare (by omega)
  have := fits.detectors
  have small := count_le (B := B) pe.sub
  rw [wlp_seq, wlp_seq, wlp_set, wlp_seq, wlp_set]
  refine isLeaf_right (by show τ.var 26 ≤ _; omega) fun υ same' leaf' => ?_
  have v26 : υ.var 26 = d := (same'.var 26 (by decide)).trans eq
  have v30 : υ.var 30 = d := (same'.var 30 (by decide)).trans eq
  have v45 : υ.var 45 = B.detectors := (same'.var 45 (by decide)).trans rfl
  rw [wlp_seq]
  refine walk_right fits (s := s) (F₀ := F) (d := d) (rest := rest + (B.detectors - (d + 1))) ⟨F', ?_, by omega, ?_, fun u _ le no => bare u (by omega),
    by omega, by omega, ?_⟩ ?_ fun ω same'' F'' pe' none' left' => ?_
  · rw [same'.var 2 (by decide), same'.bit 0 (by decide), same'.bit 9 (by decide)]
    exact ⟨pe.forest, pe.sub, by rw [same'.word 7 (by decide)]; exact pe.degree, by rw [same'.word 8 (by decide)]; exact pe.link, pe.explains, pe.taken,
      pe.chosen, pe.answer⟩
  · rw [leaf', v30, same'.word 7 (by decide)]
    show τ.var 26 < _ ∧ τ.word 7 (τ.var 26) = 1 ↔ _
    rw [eq]; rfl
  · rw [same'.turns (by decide)]; show _ ≤ τ.turns - 1; omega
  · rw [same'.word 1 (by decide), same'.word 2 (by decide)]
    show ∀ e < B.graph.length, τ.word 1 e = _ ∧ τ.word 2 e = _
    rw [same.word 1 (by decide), same.word 2 (by decide)]; exact w12
  · have w26 : ω.var 26 = d := (same''.var 26 (by decide)).trans v26
    rw [wlp_next, w26]
    exact ⟨mod_small (by omega), F'', ⟨pe'.forest, pe'.sub, pe'.degree, pe'.link, pe'.explains, pe'.taken, pe'.chosen, pe'.answer⟩,
      fun u hu => none' u (by omega) (by omega), left'⟩

theorem done_right (fits : Fits B) (none : ∀ v < B.detectors, σ.bit 0 v = false) (zero : σ.var 47 = 0) (enough : B.detectors ≤ σ.turns)
    (h : ∀ τ, But done.writes σ τ → Q τ) : wlp B true done Q σ := by
  refine upto (n := B.detectors) (fun _ _ => True) 0 0 rfl zero trivial (by omega) (fun k τ hk same eq _ left more => ?_) fun τ same _ _ => h τ same
  have := fits.detectors
  unfold next
  straight
  simp only [eq, same.bit 0 (by decide), none k hk]
  exact ⟨by decide, mod_small (by omega), by omega⟩

/-- A syndrome is zero if no detector sees anything. -/
theorem syndrome_zero (fits : Fits B) {x : Choice} (h : ∀ v ≤ B.net.n, B.net.sees x v = false) : B.graph.syndrome x = 0 := by
  refine Nat.eq_of_testBit_eq fun v => ?_
  rw [Nat.zero_testBit]
  by_cases hv : v < B.detectors
  · rw [fits.pairs.sees_bit hv]; exact h v (Nat.le_of_lt hv)
  · have := syndrome_sum (v := v) B.graph x good.once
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

/-- Its loops take at most so many turns together. -/
def needs (B : Board) : Nat := B.graph.length * (wide B + 1) + (B.detectors + 1) + B.detectors +
  (B.detectors * (2 * B.graph.length + 1) + B.detectors * B.detectors) + (B.detectors + (wide B + 1) * min B.detectors B.graph.length) + B.detectors

/-- **Union-find finds what the errors `E` flip**, if they weigh less than half as much as each set of edges without syndrome that flips an
observable. -/
theorem right (fits : Fits B) {E : Choice} {turns : Nat}
    (far : ∀ Z, B.graph.syndrome Z = 0 → B.graph.observables Z ≠ 0 → 2 * B.graph.weight E < B.graph.weight Z)
    (enough : needs B ≤ turns) :
    wlp B true cmd (fun σ => σ.var 0 = B.graph.observables E) (start (B.graph.syndrome E) turns) := by
  have := fits.detectors
  obtain ⟨r₃, h₃⟩ : ∃ r, r = B.detectors + (B.detectors + (wide B + 1) * min B.detectors B.graph.length) := ⟨_, rfl⟩
  obtain ⟨r₂, h₂⟩ : ∃ r, r = r₃ + (B.detectors * (2 * B.graph.length + 1) + B.detectors * B.detectors) := ⟨_, rfl⟩
  have enough : r₂ + B.detectors + (B.detectors + 1) + B.graph.length * (wide B + 1) ≤ turns := by unfold needs at enough; omega
  unfold cmd
  simp only [wlp_seq, wlp_set]
  have bits (v : Nat) (hv : v < B.detectors) : (start (B.graph.syndrome E) turns).bit 0 v = B.net.sees E v := by
    rw [← fits.pairs.sees_bit hv]; simp [start]
  refine ends_right fits (rest := r₂ + B.detectors + (B.detectors + 1)) rfl enough fun σ₁ s₁ w12 t₁ => ?_
  refine clusters_right fits (rest := r₂ + B.detectors) rfl t₁ fun σ₂ s₂ w3 t₂ => ?_
  refine fired_right fits (rest := r₂) rfl ?_ ?_ t₂ fun σ₃ s₃ w4 rim v1 t₃ => ?_
  · exact (s₂.var 1 (by decide)).trans (s₁.var 1 (by decide))
  · exact (congrFun (s₂.word 4 (by decide)) _).trans (congrFun (s₁.word 4 (by decide)) _)
  have b₃ : σ₃.bit 0 = (start (B.graph.syndrome E) turns).bit 0 := (s₃.bit 0 (by decide)).trans ((s₂.bit 0 (by decide)).trans (s₁.bit 0 (by decide)))
  have b₂ : σ₂.bit 0 = (start (B.graph.syndrome E) turns).bit 0 := (s₂.bit 0 (by decide)).trans (s₁.bit 0 (by decide))
  have w4 (v : Nat) (hv : v < B.detectors) : σ₃.word 4 v = (B.net.sees E v).toNat :=
    (w4 v hv).trans (congrArg Bool.toNat ((congrFun b₂ v).trans (bits v hv)))
  have w7 (v : Nat) : σ₃.word 7 v = 0 := (congrFun ((s₃.word 7 (by decide)).trans ((s₂.word 7 (by decide)).trans (s₁.word 7 (by decide)))) v)
  have w8 (v : Nat) : σ₃.word 8 v = 0 := (congrFun ((s₃.word 8 (by decide)).trans ((s₂.word 8 (by decide)).trans (s₁.word 8 (by decide)))) v)
  have w5 (e : Nat) : σ₃.word 5 e = 0 := (congrFun ((s₃.word 5 (by decide)).trans ((s₂.word 5 (by decide)).trans (s₁.word 5 (by decide)))) e)
  have w3 (v : Nat) (hv : v ≤ B.detectors) : σ₃.word 3 v = v := (congrFun (s₃.word 3 (by decide)) v).trans (w3 v hv)
  have w12 : ∀ e < B.graph.length, σ₃.word 1 e = B.one e ∧ σ₃.word 2 e = B.two e := by
    rw [s₃.word 1 (by decide), s₃.word 2 (by decide)]
    show ∀ e < _, σ₂.word 1 e = _ ∧ σ₂.word 2 e = _
    rw [s₂.word 1 (by decide), s₂.word 2 (by decide)]; exact w12
  refine grow_right fits (O := fun i e => (B.flips e).testBit i) (E := E) (c := id) (odd := σ₃.word 4) (g := fun _ => 0) (F := quiet)
    (rest := r₃) (Net.Grown.start w4 rim) ⟨?_, w3, fun _ _ => rfl, fun v _ => ?_, fun v _ => ?_⟩
    w12 (fun e _ => w5 e) rfl ?_ fun σ₄ s₄ c odd g F gr ho calm t₄ => ?_
  · show σ₃.var 1 = _
    rw [v1, tot, rim, Nat.zero_add]
    exact tot_congr fun v hv => (congrArg Bool.toNat ((congrFun b₂ v).trans (bits v hv))).trans (w4 v hv).symm
  · exact (w7 v).trans (degree_zero (F := quiet) fun _ _ q => (nomatch q)).symm
  · exact (w8 v).trans xors_none.symm
  · show _ ≤ σ₃.turns; omega
  have b₄ : σ₄.bit 0 = (start (B.graph.syndrome E) turns).bit 0 := (s₄.bit 0 (by decide)).trans b₃
  have b₉ : σ₄.bit 9 = fun _ => false := (s₄.bit 9 (by decide)).trans ((s₃.bit 9 (by decide)).trans ((s₂.bit 9 (by decide)).trans (s₁.bit 9 (by decide))))
  have v2 : σ₄.var 2 = 0 := (s₄.var 2 (by decide)).trans ((s₃.var 2 (by decide)).trans ((s₂.var 2 (by decide)).trans (s₁.var 2 (by decide))))
  have few : count B F ≤ B.detectors := by
    have := gr.few
    show tot B.net.m _ ≤ B.net.n; omega
  have : (wide B + 1) * count B F ≤ (wide B + 1) * min B.detectors B.graph.length :=
    Nat.mul_le_mul_left _ (Nat.le_min.2 ⟨few, count_edges⟩)
  obtain ⟨y, sub, sees⟩ := gr.explained calm
  rw [wlp_set, wlp_seq]
  refine peel_right fits (s := B.net.sees E) (F := F) (rest := B.detectors) ⟨gr.forest, fun _ _ t => t, ho.degree, fun v hv _ => ho.link v hv,
    ⟨y, sub, fun v hv => (sees v hv).trans ((congrFun b₄ v).trans (bits v hv)).symm⟩, fun v hv => ?_, fun e _ t => ?_, ?_⟩ few rfl ?_ ?_
    fun σ₅ s₅ F' pe leaves t₅ => ?_
  · show (σ₄.bit 0 v ^^ B.net.sees (σ₄.bit 9) v) = _
    rw [b₄, b₉, bits v hv, show B.net.sees (fun _ => false) v = false from sees_none, Bool.xor_false]
  · cases t.symm.trans (congrFun b₉ e)
  · show σ₄.var 2 = B.graph.observables (σ₄.bit 9)
    rw [v2, b₉]
    exact Nat.eq_of_testBit_eq fun i => by rw [Nat.zero_testBit, Board.observables_bit]; exact (par_false.symm.trans (par_congr fun _ _ => rfl))
  · show ∀ e < _, σ₄.word 1 e = _ ∧ σ₄.word 2 e = _
    rw [s₄.word 1 (by decide), s₄.word 2 (by decide)]; exact w12
  · show _ ≤ σ₄.turns; omega
  have empty := pe.forest.empty leaves
  have quiet (v : Nat) (hv : v < B.detectors) : σ₅.bit 0 v = false := by
    obtain ⟨y, sub, sees⟩ := pe.explains
    rw [← sees v hv]
    refine (par_congr fun e he => ?_).trans par_false
    cases t : y e with
    | false => rfl
    | true => cases (sub e he t).symm.trans (empty e he)
  rw [wlp_seq, wlp_set, wlp_seq]
  refine done_right fits quiet rfl t₅ fun σ₆ s₆ => ?_
  show σ₆.var 2 = _
  rw [s₆.var 2 (by decide)]
  show σ₅.var 2 = _
  rw [pe.answer]
  refine Nat.eq_of_testBit_eq fun i => ?_
  rw [Board.observables_bit, Board.observables_bit]
  refine gr.right (x := σ₅.bit 9) (i := i) (fun e he t => (pe.chosen e he t).1) (fun v hv => ?_) fun Z even flips => ?_
  · have := pe.taken v hv
    rwa [quiet v hv, Bool.false_xor] at this
  · rw [← Board.weight_length, ← Board.weight_length]
    refine far Z (syndrome_zero fits even) fun no => ?_
    have := (Board.observables_bit (B := B) (x := Z) (i := i)).trans flips
    rw [no, Nat.zero_testBit] at this; cases this


/-! ## The promise -/

/-- What the text of union-find promises to correct: a set of errors that weighs less than half of the distance.  The graph is one for
matching, its weights are not so large that twice one is no word, and it is not so large that the number of turns is none. -/
def Few (B : Board) (x : Choice) : Prop :=
  B.graph.BelowDistance (2 * B.graph.weight x) ∧ B.graph.length + B.detectors < 65526 ∧
    ∀ e < B.graph.length, (B.ends e).length ≤ 2 ∧ B.weight e < 2 ^ 31

/-- The conditions about the graph, as a computation. -/
theorem few_of {x : Choice} (far : B.graph.BelowDistance (2 * B.graph.weight x)) (small : B.graph.length + B.detectors < 65526)
    (all : (B.graph.all fun g => decide (g.D.length ≤ 2) && decide (g.w < 2 ^ 31)) = true) : Few B x :=
  ⟨far, small, fun e he => by
    have := List.all_eq_true.1 all _ (List.getElem_mem he)
    simp only [Bool.and_eq_true, decide_eq_true_eq] at this
    unfold Board.ends Board.weight
    rw [List.getElem?_eq_getElem he]; exact this⟩

private theorem fits {x : Choice} (few : Few B x) : Fits B := by
  obtain ⟨_, small, all⟩ := few
  refine ⟨by show _ < 2 ^ 32; omega, by show _ < 2 ^ 32; omega, fun e => ?_, fun e => ?_⟩ <;> by_cases h : e < B.graph.length
  · exact (all e h).1
  · unfold Board.ends; rw [List.getElem?_eq_none (Nat.not_lt.1 h)]; exact Nat.zero_le _
  · have := (all e h).2; show _ < 2 ^ 32 - 1; omega
  · unfold Board.weight; rw [List.getElem?_eq_none (Nat.not_lt.1 h)]; exact Nat.zero_lt_of_lt (show 0 < 2 ^ 32 - 1 by decide)

/-- What the limits in the text allow its loops together: the sum that Python makes of them. -/
def loops : Size :=
  .add (.add (.add (.add (.add (.add (.num 0) (.mul (.over .edges (.num 0)) (.add (.add (.num 0) (.mul (.longest false) (.num 1))) (.num 1))))
    (.mul (.over nodes (.num 0)) (.num 1)))
    (.mul (.over .detectors (.num 0)) (.num 1)))
    (.mul .detectors (.add (.add (.add (.num 0) (.mul (.over .edges (.num 0)) (.num 1)))
      (.mul (.over .edges (.num 0)) (.add (.add (.num 0) (.add (.add (.num 0) (.add (.add (.num 0) (.mul (.over .detectors (.num 0)) (.num 1)))
        (.num 0))) (.num 0))) (.num 1)))) (.num 1))))
    (.mul (.over .detectors (.num 0)) (.add (.add (.num 0) (.mul .detectors (.add (.add (.num 0) (.add (.add (.num 0)
      (.mul (.longest false) (.num 1))) (.num 0))) (.num 1)))) (.num 1))))
    (.mul (.over .detectors (.num 0)) (.num 1))

/-- The number of instructions that the text promises: `300·(g.edges + g.detectors + 10)²`. -/
def steps : Size := .mul (.num 300) (.pow (.add (.add .edges .detectors) (.num 10)) (.num 2))

private theorem loops_val : loops.val B = B.graph.length * (wide B + 1) + (B.detectors + 1) + B.detectors +
    B.detectors * (B.graph.length + B.graph.length * (B.detectors + 1) + 1) + B.detectors * (B.detectors * (wide B + 1) + 1) + B.detectors := by
  show ((((((0 + (B.graph.length - 0) * ((0 + wide B * 1) + 1)) + (B.detectors + 1 - 0) * 1) + (B.detectors - 0) * 1) +
    B.detectors * (((0 + (B.graph.length - 0) * 1) + (B.graph.length - 0) * ((0 + ((0 + ((0 + (B.detectors - 0) * 1) + 0)) + 0)) + 1)) + 1)) +
    (B.detectors - 0) * ((0 + B.detectors * ((0 + ((0 + wide B * 1) + 0)) + 1)) + 1)) + (B.detectors - 0) * 1) = _
  simp only [Nat.sub_zero, Nat.mul_one, Nat.zero_add, Nat.add_zero]

/-- **The limits in the text are high enough.** -/
theorem enough {x : Choice} (few : Few B x) {turn first : Nat} (one : 0 < turn) (short : turn ≤ 300) (start : first ≤ 29700) :
    needs B ≤ limit loops (some steps) turn first B := by
  have two : wide B ≤ 2 := wide_le fun e he => (few.2.2 e he).1
  obtain ⟨_, small, _⟩ := few
  show needs B ≤ min (min (loops.val B) ((300 * (B.graph.length + B.detectors + 10) ^ 2 - first) / turn)) (IR.size - 1)
  rw [loops_val]
  unfold needs
  generalize B.graph.length = m at *
  generalize B.detectors = d at *
  generalize wide B = k at *
  have sum : (m + d + 10) ^ 2 = m * m + 2 * (d * m) + d * d + 20 * m + 20 * d + 100 := by
    rw [Nat.pow_two]; simp only [Nat.mul_add, Nat.add_mul, Nat.mul_comm m d]; omega
  have square : (m + d + 10) ^ 2 ≤ 65535 ^ 2 := Nat.pow_le_pow_left (by omega) 2
  have last : (k + 1) * min d m ≤ 3 * d := Nat.mul_le_mul (by omega) (Nat.min_le_left ..)
  have long : m * (k + 1) ≤ 3 * m := Nat.mul_comm m (k + 1) ▸ Nat.mul_le_mul_right _ (by omega)
  have low : d * (2 * m + 1) = 2 * (d * m) + d := by rw [Nat.mul_add, Nat.mul_one, Nat.mul_left_comm]
  have below : m * (k + 1) + (d + 1) + d + (d * (2 * m + 1) + d * d) + (d + (k + 1) * min d m) + d + 99 ≤ (m + d + 10) ^ 2 := by omega
  refine Nat.le_min.2 ⟨Nat.le_min.2 ⟨?_, (Nat.le_div_iff_mul_le one).2 ?_⟩, by show _ ≤ 2 ^ 32 - 1; omega⟩
  · have : (k + 1) * min d m ≤ d * (m * d) + d * (d * k) := by
      rcases Nat.eq_zero_or_pos m with p | p
      · subst p; simp
      · rcases Nat.eq_zero_or_pos d with q | q
        · subst q; simp
        · have : (k + 1) * min d m ≤ (m + k) * d := Nat.mul_le_mul (by omega) (Nat.min_le_left ..)
          have : (m + k) * d ≤ d * ((m + k) * d) := Nat.le_mul_of_pos_left _ q
          have : d * ((m + k) * d) = d * (m * d) + d * (d * k) := by rw [Nat.add_mul, Nat.mul_add, Nat.mul_comm k d]
          omega
    have : d * (m + m * (d + 1) + 1) = 2 * (d * m) + d * (m * d) + d := by simp only [Nat.mul_add, Nat.mul_one]; omega
    have : d * (d * (k + 1) + 1) = d * (d * k) + d * d + d := by simp only [Nat.mul_add, Nat.mul_one]
    omega
  · generalize m * (k + 1) + (d + 1) + d + (d * (2 * m + 1) + d * d) + (d + (k + 1) * min d m) + d = n at *
    have : n * turn ≤ n * 300 := Nat.mul_le_mul_left _ short
    omega

/-- **`UnionFind ⊨ ∀ T, 2·weight(T) < g.distance: { s = ∂T } ↦ { c = L(T) }`**, for every graph for matching, and for the instructions that run: they have an
answer, and it is what the errors `T` flip. -/
theorem corrects {M : Plan} {p : Stmt} (c : Compiles M cmd 0 p) {turn first : Nat} (one : 0 < turn) (short : turn ≤ 300) (start : first ≤ 29700)
    (sound : (tabled M B (limit loops (some steps) turn first B) p).sound = true)
    (sized : (tabled M B (limit loops (some steps) turn first B) p).sized = true) :
    (tabled M B (limit loops (some steps) turn first B) p).promising.Right B.graph (Few B) :=
  Named.corrects c good.inside sound sized fun _ few => right (fits few) few.1 (enough few one short start)

end DecoderProof.IR.Named.UnionFind
