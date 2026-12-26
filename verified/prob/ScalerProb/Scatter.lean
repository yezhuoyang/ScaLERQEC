import ScalerProb.Tables
import ScalerCore.Bits

/-!
# `scatter` samples the noise model

`Model.scatter` (the C function `scaler_scatter`) reads one word for the number of events and one for each event.
Here we put the pieces together: if the words are independent and uniform, then the bits that it flips have the law
of independent shots of the noise model, up to a total variation distance that is explicit in the weights of the two
alias tables (`scatter_law`).
-/

namespace ScalerProb

open Finset ProbabilityTheory ScalerCore
open scoped ENNReal NNReal

/-- A block of columns as the sampler has prepared it (`Sampler::Block` in `sampler.hpp`), for chunks of `2^m` shots
with `words` words per shot, together with the rates of its columns. -/
structure Block (m words : ℕ) where
  /-- `b.count`, the table for the number of events in a whole chunk -/
  count : Alias
  /-- `b.event`, the table for the column of an event -/
  event : Alias
  /-- `b.columns` -/
  columns : Model.Columns
  /-- the number of columns -/
  size : ℕ
  /-- `rate` in the constructor of `Sampler` -/
  rate : Fin size → ℝ≥0
  event_lo : event.lo = 0
  /-- The bits of a word that choose the slot do not overlap with those that choose the row. -/
  bits : event.k + m ≤ 24
  packed : Packed columns size words
  /-- `alias.hpp` has checked that all weights are 0 but those of the columns, which have positive rates. -/
  drawn : ∀ c, weight event.slots c ≠ 0 → ∃ h : c < size, rate ⟨c, h⟩ ≠ 0
  some_rate : ∑ c, rate c ≠ 0

namespace Block

variable {m words : ℕ} (b : Block m words)

/-- **The noise model** of the block, for one shot and its output bits `0, …, D - 1`: column `c` fires with probability
`(1 - exp (-2 rate c)) / 2`, independently of the others. An output bit is the XOR of the columns that fire and
contain it. -/
noncomputable def noise (D : ℕ) : PMF (Fin D → Bool) :=
  ScalerProb.noise (fun c => flipLaw (b.rate c)) fun c j => b.columns.flips c j

/-- The mean number of events in a chunk, `2^m` times the sum of the rates. -/
noncomputable def mean : ℝ≥0 := 2 ^ m * ∑ c, b.rate c

/-- What the table `event` should draw: column `c` with probability `rate c / (sum of all rates)`. -/
noncomputable def columnLaw : PMF ℕ := (eventLaw b.rate b.some_rate).map Fin.val

/-- The rows of a chunk after `scaler_scatter`, if the rows were `out` before and the random words are
`word 0, word 1, …` -/
def scatter (word : ℕ → UInt64) (out : Array UInt64) : Array UInt64 :=
  Model.scatter b.count.slots b.count.shift b.count.lo b.event.slots b.event.shift (rowMask m) words b.columns word out

/-- What a list of events (row, column) flips: bit `j` of row `i` is flipped by the parity of the number of events that
are in this row and have a column that contains the bit. -/
def flipsOf (cols : Model.Columns) {B D : ℕ} (l : List (ℕ × ℕ)) (i : Fin B) (j : Fin D) : Bool :=
  xorList (fun e => e.1 == (i : ℕ) && cols.flips e.2 j) l

/-- What `scatter` flips, as a computation that reads random words. -/
def flips (D : ℕ) : Reader (Fin (2 ^ m) → Fin D → Bool) :=
  (Reader.read fun r => .list (Model.event b.event.slots b.event.shift (rowMask m)) (b.count.pick r)).map
    (flipsOf b.columns)

/-- `Model.bit_scatter` of `ScalerCore/Bits.lean`, in these terms: `scatter` reads `n + 1` words, where `n` is the number
of events, and XORs `flips` into the rows. -/
theorem scatter_eq (word : ℕ → UInt64) {out : Array UInt64} (hout : 2 ^ m * words ≤ out.size) {D : ℕ}
    (hD : D ≤ 64 * words) :
    ((b.flips D).run word).2 = b.count.pick (word 0) + 1 ∧ ∀ (i : Fin (2 ^ m)) (j : Fin D),
      Model.bit words (b.scatter word out) i j = (Model.bit words out i j ^^ ((b.flips D).run word).1 i j) := by
  simp only [flips, Reader.run_map, Reader.run, Reader.run_list, true_and]
  intro i j
  rw [scatter, Model.bit_scatter b.packed.fits (j.2.trans_le hD) ((Nat.mul_le_mul_right words i.2).trans hout), flipsOf,
    xorList_eq_foldl, List.foldl_map]
  rfl

theorem law_flips (D : ℕ) :
    (b.flips D).law = (b.count.law.bind (draws (withRow m b.event.law))).map (flipsOf b.columns) := by
  rw [flips, Reader.law_map, Reader.law, ← b.event.map_event b.event_lo b.bits]
  simp only [Reader.law_list, Alias.law, PMF.bind_map, Function.comp_def]

/-- The noise model in the same form: `2^m` independent shots are a Poisson stream of events with random rows. -/
theorem indep_noise (D : ℕ) :
    (indep fun _ : Fin (2 ^ m) => b.noise D) =
      ((poissonPMF b.mean).bind (draws (withRow m b.columnLaw))).map (flipsOf b.columns) := by
  have : NeZero (2 ^ m) := ⟨by positivity⟩
  have hsum : ∑ e : Fin (2 ^ m) × Fin b.size, b.rate e.2 = b.mean := by simp [Fintype.sum_prod_type, mean]
  have h' : ∑ e : Fin (2 ^ m) × Fin b.size, b.rate e.2 ≠ 0 := by
    rw [hsum]; exact mul_ne_zero (by positivity) b.some_rate
  have hrow : (eventLaw (fun e : Fin (2 ^ m) × Fin b.size => b.rate e.2) h').map (fun e => ((e.1 : ℕ), (e.2 : ℕ))) =
      withRow m b.columnLaw := by
    rw [eventLaw_shots b.rate b.some_rate, PMF.map_bind]
    simp only [PMF.map_comp, Function.comp_def, columnLaw, withRow]
  unfold noise
  rw [← events_noise_chunk, events, dif_neg h', ← hrow, hsum, PMF.map_bind, PMF.map_bind]
  simp only [← draws_map, PMF.map_comp]
  congr 1
  funext n
  congr 1
  funext l i j
  simp only [Function.comp_apply, flipsOf, xorList_map]
  congr 1
  funext e
  simp only [Function.comp_apply, Fin.ext_iff]
  rfl

/-- The error of a chunk that is due to the count table. -/
noncomputable def countError : ℝ≥0∞ := tv b.count.law (poissonPMF b.mean)

/-- The error of a chunk that is due to the table of columns: the mean number of events times the distance between
the weights of the table and the exact probabilities. -/
noncomputable def columnError : ℝ≥0∞ := b.mean * tv b.event.law b.columnLaw

theorem tv_flips (D : ℕ) : tv (b.flips D).law (indep fun _ : Fin (2 ^ m) => b.noise D) ≤ b.countError + b.columnError := by
  rw [law_flips, indep_noise]
  refine (tv_map_le ..).trans ((tv_events_le ..).trans ?_)
  rw [countError, columnError]
  gcongr
  exact tv_withRow_le ..

/-- The same error, measured in a way that is better suited to many chunks (`Runs.lean`): the mean number of events
times the chi-squared distance. -/
noncomputable def chi : ℝ := b.mean * (chi2 b.event.law b.columnLaw).toReal

theorem chi2_columns_ne_top : chi2 b.event.law b.columnLaw ≠ ∞ :=
  chi2_table_ne_top b.event b.event_lo b.some_rate b.drawn

theorem close_flips (D : ℕ) :
    Close b.countError b.chi (b.flips D).law (indep fun _ : Fin (2 ^ m) => b.noise D) := by
  rw [law_flips, indep_noise]
  have h := chi2_withRow_le m b.event.law b.columnLaw
  refine ((close_events b.count.law b.mean (ne_top_of_le_ne_top b.chi2_columns_ne_top h)).mono le_rfl ?_).map _
  exact mul_le_mul_of_nonneg_left (ENNReal.toReal_mono b.chi2_columns_ne_top h) b.mean.coe_nonneg

theorem depth_flips {M : ℕ} (hM : ∀ r, b.count.pick r < M) (D : ℕ) : (b.flips D).depth ≤ M := by
  rw [flips, Reader.depth_map, Reader.depth]
  simp only [Reader.depth_list]
  have := hM 0
  have : (univ.sup fun r => b.count.pick r) ≤ M - 1 := Finset.sup_le fun r _ => by have := hM r; omega
  omega

end Block

/-- **The law of `scatter`.** Let a block of columns be prepared for chunks of `2^m` shots, let `out` be the rows of a
chunk with any contents, and `D` the number of output bits. If the `M` words that the kernel reads are independent and
uniform, then the pattern of bits that `scaler_scatter` flips in the chunk has the law of `2^m` independent shots of the
noise model, up to the total variation distance `ε = b.countError + b.columnError`:

* `countError`: half the sum over `n` of `|w n / 2^(k+40) - Pois(n; 2^m Λ)|`, where `w n` is the integer weight of `n`
  in the count table and `Λ` the sum of the rates;
* `columnError`: `2^m Λ` times half the sum over all columns `c` of `|w c / 2^(k+40) - rate c / Λ|`.

(`two_mul_tv` and `Alias.law_apply` say that these are the values of the two definitions; `epsilon.py` computes them for
the tables of a circuit.) No event of the simulation, and no statistic of the chunk, has a probability that differs by
more than `ε` from what the noise model says (`prob_le_add_tv`). -/
theorem scatter_law {m words : ℕ} (b : Block m words) {out : Array UInt64} (hout : 2 ^ m * words ≤ out.size)
    {D : ℕ} (hD : D ≤ 64 * words) {M : ℕ} (hM : ∀ r, b.count.pick r < M) :
    tv ((uniformWords M).map fun w (i : Fin (2 ^ m)) (j : Fin D) =>
          Model.bit words out i j ^^ Model.bit words (b.scatter (extend w) out) i j)
        (indep fun _ : Fin (2 ^ m) => b.noise D) ≤ b.countError + b.columnError := by
  have h : (fun (w : Fin M → UInt64) (i : Fin (2 ^ m)) (j : Fin D) =>
      Model.bit words out i j ^^ Model.bit words (b.scatter (extend w) out) i j) =
      fun w => ((b.flips D).run (extend w)).1 := by
    funext w i j
    rw [(b.scatter_eq (extend w) hout hD).2, ← Bool.xor_assoc, Bool.xor_self, Bool.false_xor]
  rw [h, uniformWords_run _ M (b.depth_flips hM D)]
  exact b.tv_flips D

end ScalerProb
