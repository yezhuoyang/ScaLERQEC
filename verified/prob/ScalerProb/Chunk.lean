import ScalerProb.Stages

/-!
# A whole chunk, and whole runs

`Sampler::chunk` in `sampler.cpp` goes through its blocks, then the columns in groups, then the background. Each stage reads
random words where the previous one stopped, and XORs something into the rows of the chunk. (Of long shots, the program holds
only a part of the rows at a time; `Window.lean` shows that this makes no difference.) `chunk_law` says that the rows have the
law of independent shots of the noise model, up to an explicit error, and `run_law` says it for all chunks of a run together.
`Sampler.noise_eq` says that this noise model is the law of `faults.hpp`, if the constructor of `Sampler` has distributed the
columns correctly.
-/

namespace ScalerProb

open Finset ProbabilityTheory ScalerCore
open scoped ENNReal NNReal

/-- One stage of `Sampler::chunk`, for chunks of `2^m` shots with `words` words per shot. -/
inductive Stage (m words : ℕ)
  /-- an element of `blocks_`, sampled by `scaler_scatter` -/
  | block (b : Block m words)
  /-- `grouped_`, sampled by `scaler_draw`, `scaler_sum`, `scaler_draw`, `scaler_dedupe` and `scaler_apply` -/
  | grouped (g : Grouped words)
  /-- `background_` -/
  | background (b : Background words)

/-- `Sampler` in `sampler.hpp`: the stages of `Sampler::chunk`. -/
abbrev Sampler (m words : ℕ) := List (Stage m words)

variable {m words : ℕ}

namespace Stage

/-- The noise model of the stage, for one shot with the output bits `0, …, D - 1`. -/
noncomputable def noise (D : ℕ) : Stage m words → PMF (Fin D → Bool)
  | block b => b.noise D
  | grouped g => g.noise D
  | background b => b.noise D

/-- What the stage flips in the rows of a chunk, as a computation that reads random words. -/
def flips (D : ℕ) : Stage m words → Reader (Fin (2 ^ m) → Fin D → Bool)
  | block b => b.flips D
  | grouped g => g.flips (2 ^ m) D
  | background b => b.flips (2 ^ m) D

/-- The error of a chunk due to the tables for the numbers of events. -/
noncomputable def countError : Stage m words → ℝ≥0∞
  | block b => b.countError
  | grouped g => 2 ^ m * tv g.count.law (poissonPMF g.mean)
  | background _ => 0

/-- The error of a chunk due to the tables of columns, as a total variation distance … -/
noncomputable def columnError : Stage m words → ℝ≥0∞
  | block b => b.columnError
  | grouped g => 2 ^ m * (g.mean * tv g.event.law g.columnLaw)
  | background _ => 0

/-- … and in the form that is better suited to many chunks (see `Runs.lean`): the mean number of events in the chunk times
the chi-squared distance between the weights of the table and the exact probabilities. -/
noncomputable def chi : Stage m words → ℝ
  | block b => b.chi
  | grouped g => 2 ^ m * (g.mean * (chi2 g.event.law g.columnLaw).toReal)
  | background _ => 0

theorem close_tv (D : ℕ) (s : Stage m words) :
    Close (s.countError + s.columnError) 0 (s.flips D).law (indep fun _ : Fin (2 ^ m) => s.noise D) := by
  cases s with
  | block b => exact .of_tv (b.tv_flips D)
  | grouped g =>
    have h := (Close.of_tv (g.tv_shot D)).indep_const (2 ^ m)
    simp only [flips, noise, countError, columnError, g.law_flips, ← mul_add]
    simpa using h
  | background b =>
    simp only [flips, noise, countError, columnError, b.law_flips, add_zero]
    exact .refl _

theorem close_chi (D : ℕ) (s : Stage m words) :
    Close s.countError s.chi (s.flips D).law (indep fun _ : Fin (2 ^ m) => s.noise D) := by
  cases s with
  | block b => exact b.close_flips D
  | grouped g =>
    have h := (g.close_shot D).indep_const (2 ^ m)
    simp only [flips, noise, countError, chi, g.law_flips]
    simpa using h
  | background b =>
    simp only [flips, noise, countError, chi, b.law_flips]
    exact .refl _

end Stage

/-- Errors of successive stages add up. -/
theorem Close.xor {n D : ℕ} {a a' : ℝ≥0∞} {b b' : ℝ} {p q : Reader (Fin n → Fin D → Bool)} {P Q : Fin n → PMF (Fin D → Bool)}
    (h : Close a b p.law (ScalerProb.indep P)) (h' : Close a' b' q.law (ScalerProb.indep Q)) :
    Close (a + a') (b + b') (p.xor q).law (ScalerProb.indep fun i => conv (P i) (Q i)) := by
  rw [indep_conv, Reader.xor, Reader.law_bind]
  simp only [Reader.law_map]
  exact h.bind fun x => h'.map _

namespace Sampler

/-- **The noise model** of the sampler, for one shot: the XOR of the independent contributions of its stages. -/
noncomputable def noise (D : ℕ) (S : Sampler m words) : PMF (Fin D → Bool) :=
  S.foldr (fun s P => conv (s.noise D) P) (PMF.pure fun _ => false)

/-- What the stages flip in the rows of a chunk, as a computation that reads random words. -/
def flips (D : ℕ) (S : Sampler m words) : Reader (Fin (2 ^ m) → Fin D → Bool) :=
  S.foldr (fun s p => (s.flips D).xor p) (.done fun _ _ => false)

/-- The bits in the rows of a chunk, as a function of the words that the generator gives. -/
def pattern (S : Sampler m words) (D : ℕ) {M : ℕ} (w : Fin M → UInt64) : Fin (2 ^ m) → Fin D → Bool :=
  ((S.flips D).run (extend w)).1

theorem close_flips (D : ℕ) (a : Stage m words → ℝ≥0∞) (b : Stage m words → ℝ)
    (h : ∀ s : Stage m words, Close (a s) (b s) (s.flips D).law (indep fun _ : Fin (2 ^ m) => s.noise D))
    (S : Sampler m words) :
    Close (S.map a).sum (S.map b).sum (S.flips D).law (indep fun _ : Fin (2 ^ m) => S.noise D) := by
  unfold flips noise
  induction S with
  | nil => rw [List.map_nil, List.map_nil, List.foldr_nil, List.foldr_nil, Background.indep_pure]; exact .refl _
  | cons s S ih => simpa using (h s).xor ih

theorem law_pattern (S : Sampler m words) (D : ℕ) {M : ℕ} (hM : (S.flips D).depth ≤ M) :
    (uniformWords M).map (S.pattern D) = (S.flips D).law := uniformWords_run _ M hM

end Sampler

/-- **The law of a chunk.** If the words that `Sampler::chunk` reads are independent and uniform, then the bits that it
writes have the law of `2^m` independent shots of the noise model, up to the total variation distance `ε`, the sum of the
errors of the tables. (`D` is the number of output bits, `M` any upper bound of the number of words read.) -/
theorem chunk_law (S : Sampler m words) (D : ℕ) {M : ℕ} (hM : (S.flips D).depth ≤ M) :
    tv ((uniformWords M).map (S.pattern D)) (indep fun _ : Fin (2 ^ m) => S.noise D) ≤
      (S.map fun s => s.countError + s.columnError).sum := by
  rw [S.law_pattern D hM]
  have h := (S.close_flips D _ _ (Stage.close_tv D)).tv_le
  simpa using h

/-- **The error of a run** of `K` chunks: the smaller one of two bounds. The first one adds up the errors of all tables in all
chunks. The second one does so only for the tables of the numbers of events. The errors of the tables of columns are small and
independent, so they add up like a random walk, to `√(exp (K χ) - 1) / 2`, where `χ` is the sum over these tables of the mean
number of events in a chunk times `Σ_c (p c - q c)² / q c` (table `p`, exact `q`). `epsilon.py` computes this error for a
circuit. -/
noncomputable def Sampler.error (S : Sampler m words) (K : ℕ) : ℝ≥0∞ :=
  min (K * (S.map fun s => s.countError + s.columnError).sum)
    (K * (S.map Stage.countError).sum + ENNReal.ofReal (√(Real.exp (K * (S.map Stage.chi).sum) - 1) / 2))

/-- **The law of a whole run.** Let `K` chunks be sampled with independent uniform words. No test, whatever it computes from
all `K · 2^m` shots, tells them from independent shots of the noise model with a larger advantage than the total variation
distance of the two laws, and that is at most `S.error K`. -/
theorem run_law (S : Sampler m words) (K D : ℕ) {M : ℕ} (hM : (S.flips D).depth ≤ M) :
    tv (indep fun _ : Fin K => (uniformWords M).map (S.pattern D))
      (indep fun _ : Fin K => indep fun _ : Fin (2 ^ m) => S.noise D) ≤ S.error K := by
  simp only [S.law_pattern D hM]
  refine le_min ?_ ((S.close_flips D _ _ (Stage.close_chi D)).indep_const K).tv_le
  simpa using ((S.close_flips D _ _ (Stage.close_tv D)).indep_const K).tv_le

/-! ### The constructor of `Sampler` -/

/-- The output bits that column `c` of a block flips. -/
def Block.symptoms (b : Block m words) (D : ℕ) (c : Fin b.size) (j : Fin D) : Bool := b.columns.flips c j

/-- The total rate of the columns of a block that flip exactly the output bits `s`. -/
def Block.total (b : Block m words) (D : ℕ) (s : Fin D → Bool) : ℝ≥0 := ∑ c with b.symptoms D c = s, b.rate c

/-- All basis vectors in the tables of coins: coin `i` of table `t`. -/
def Background.coin (b : Background words) (D : ℕ) (p : (t : Fin b.coins.length) × Fin (b.coins.get t).table.k) (j : Fin D) :
    Bool := (b.coins.get p.1).coin p.2 j

theorem Background.noise_eq (b : Background words) (D : ℕ) :
    b.noise D = conv (ScalerProb.coins (b.coin D)) (PMF.pure fun j => Model.bit words b.constant 0 j) := by
  refine char_injective fun a => ?_
  rw [char_conv, char_coins, noise]
  have h : ∀ cs : List (Coins words),
      char (cs.foldr (fun c P => conv (c.noise D) P) (PMF.pure fun j : Fin D => Model.bit words b.constant 0 j)) a =
        (if ∀ (t : Fin cs.length) (i : Fin (cs.get t).table.k), chi a (fun j : Fin D => (cs.get t).coin i j) = 1 then 1 else 0) *
          char (PMF.pure fun j : Fin D => Model.bit words b.constant 0 j) a := by
    intro cs
    induction cs with
    | nil => simp
    | cons c cs ih =>
      rw [List.foldr_cons, char_conv, ih, Coins.noise, char_coins, ← mul_assoc, ite_zero_mul_ite_zero, mul_one]
      congr 2
      exact propext (Fin.forall_fin_succ (P := fun t : Fin (cs.length + 1) => ∀ i : Fin ((c :: cs).get t).table.k,
        chi a (fun j : Fin D => ((c :: cs).get t).coin i j) = 1)).symm
  rw [h]
  congr 2
  exact propext ⟨fun h p => h p.1 p.2, fun h t i => h ⟨t, i⟩⟩

theorem Sampler.char_blocks (blocks : List (Block m words)) (D : ℕ) (S : Sampler m words) (a : Fin D → Bool) :
    char (Sampler.noise D (blocks.map .block ++ S)) a =
      Real.exp (∑ s, ((blocks.map fun b => b.total D s).sum : ℝ≥0) * (chi a s - 1)) * char (S.noise D) a := by
  induction blocks with
  | nil => simp
  | cons b bs ih =>
    rw [List.map_cons, List.cons_append, noise, List.foldr_cons, ← noise, char_conv, ih, ← mul_assoc, Stage.noise, Block.noise,
      char_noise, sum_by_symptoms b.rate _ fun s => chi a s - 1, ← Real.exp_add, ← sum_add_distrib]
    congr 3
    funext s
    rw [List.map_cons, List.sum_cons, NNReal.coe_add, add_mul]
    rfl

/-- **The constructor of `Sampler`.** The noise model of the sampler is the law of the fault table (`faults.hpp`) if

* for every non-empty set of output bits, the columns without a group that flip these bits have the same total rate in all
  blocks together as in the fault table,
* the same holds in each group for the columns in `grouped_`, which all have a group; `grouped_` is missing only if there
  are no groups with positive rates,
* the coins in `background_` span the same space as those of the fault table (it stores a basis),
* `constant_` are the constant flips.

So the constructor may leave out empty columns and columns with rate 0, and may distribute the others over blocks in any
way. (`D` counts the output bits as they are laid out in the rows, see `Layout`.) -/
theorem Sampler.noise_eq {C G K D : ℕ} (T : FaultTable C G (Fin D)) (coin : Fin K → Fin D → Bool) (constant : Fin D → Bool)
    (blocks : List (Block m words)) (grouped : Option (Grouped words)) (background : Background words)
    (single : ∀ s, s ≠ (fun _ => false) → (blocks.map fun b => b.total D s).sum = T.total 0 s)
    (groups : match grouped with
      | none => ∀ c, T.group c ≠ 0 → T.rate c = 0
      | some g => g.groups = G ∧ (∀ c : Fin g.size, g.groupOf c ≠ 0) ∧ ∀ i ≠ 0, ∀ s, (g.table D).total i s = T.total i s)
    (span : (∀ p, ∃ x : Fin K → Bool, background.coin D p = fun j => xorAll fun k => x k && coin k j) ∧
      ∀ k, ∃ x : (t : Fin background.coins.length) × Fin (background.coins.get t).table.k → Bool,
        coin k = fun j => xorAll fun p => x p && background.coin D p j)
    (const : ∀ j : Fin D, Model.bit words background.constant 0 j = constant j) :
    Sampler.noise D (blocks.map .block ++ (grouped.toList.map .grouped ++ [.background background]) : Sampler m words) =
      T.shot coin constant := by
  refine char_injective fun a => ?_
  have hb : char (background.noise D) a = char (conv (coins coin) (PMF.pure constant)) a := by
    rw [background.noise_eq, coins_span _ _ span.1 span.2, show (fun j : Fin D => Model.bit words background.constant 0 j) =
      constant from funext const]
  have hs : ∑ s, ((blocks.map fun b => b.total D s).sum : ℝ≥0) * (chi a s - 1) =
      ∑ c, (T.rateOf 0 c : ℝ) * (chi a (T.flips c) - 1) := by
    rw [sum_by_symptoms (T.rateOf 0) T.flips fun s => chi a s - 1]
    refine sum_congr rfl fun s _ => ?_
    by_cases h0 : s = fun _ => false
    · rw [h0]; simp
    · rw [T.sum_rateOf, single s h0]; rfl
  have hg : char (Sampler.noise D (grouped.toList.map .grouped ++ [.background background] : Sampler m words)) a =
      char T.groupLaw a * char (background.noise D) a := by
    cases grouped with
    | none =>
      rw [T.groupLaw_zero groups, char_pure]
      simp [Sampler.noise, Stage.noise, char_conv, char_pure]
    | some g =>
      obtain ⟨rfl, hne, htot⟩ := groups
      have hz : (g.table D).rateOf 0 = fun _ => 0 := funext fun c =>
        if_neg fun h => hne c (congrArg Fin.val h)
      rw [← FaultTable.groupLaw_congr _ _ htot]
      simp [Sampler.noise, Stage.noise, char_conv, char_pure, Grouped.noise, FaultTable.law, hz, char_noise]
  rw [Sampler.char_blocks, hs, hg, hb, FaultTable.shot, char_conv T.law, FaultTable.law, char_conv _ T.groupLaw, char_noise,
    mul_assoc]

end ScalerProb
