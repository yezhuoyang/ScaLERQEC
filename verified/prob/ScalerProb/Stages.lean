import ScalerProb.Groups
import ScalerProb.Scatter

/-!
# Events shot by shot, coins, and constant flips

Besides the blocks of `Scatter.lean`, `Sampler::chunk` samples columns in exclusive groups, coins, and constant flips.
`EventSampler` uses the same functions for prescribed numbers of events. Each of these stages XORs something into the rows.
Here we find the law of what it XORs.
-/

namespace ScalerProb

open Finset ProbabilityTheory ScalerCore
open scoped ENNReal NNReal

/-! ### Columns of which the events are drawn shot by shot -/

/-- Columns with their rates, and the table that draws them: `event`, `columns`, `group` and `groups` of `Sampler::Groups`,
or `event_`, `columns_`, `group_` and `groups_` of `EventSampler`. `scaler_draw` draws the events, `scaler_dedupe` replaces all
but the first event of each group by the null column, and `scaler_apply` XORs the columns into the rows. -/
structure EventTable (words : ℕ) where
  /-- the table for the column of an event -/
  event : Alias
  /-- Column number `size` is the null column, which is empty. -/
  columns : Model.Columns
  /-- the number of columns -/
  size : ℕ
  /-- the rates from which the constructor makes the table (in `EventSampler` the `draw_rate`) -/
  rate : Fin size → ℝ≥0
  /-- the group of each column; 0 is "no group" -/
  group : Array UInt64
  /-- the number of groups -/
  groups : ℕ
  event_lo : event.lo = 0
  packed : Packed columns (size + 1) words
  null : ∀ j, columns.flips size j = false
  /-- An alias table has at most `2^23` outcomes. -/
  size_lt : size < 2 ^ 32
  /-- In `EventSampler`, the null column has an entry, too. -/
  size_le : size ≤ group.size
  group_size : group.size < 2 ^ 64
  /-- `check` in `sampler.cpp` -/
  group_le : ∀ c, (group.getD c 0).toNat ≤ groups
  /-- `uint32_t groups` -/
  groups_lt : groups < 2 ^ 32
  /-- `alias.hpp` has checked that all weights are 0 but those of the columns, which have positive rates. -/
  drawn : ∀ c, weight event.slots c ≠ 0 → ∃ h : c < size, rate ⟨c, h⟩ ≠ 0
  some_rate : ∑ c, rate c ≠ 0

namespace EventTable

variable {words : ℕ} (g : EventTable words)

/-- The group of column `c`. -/
def groupOf (c : ℕ) : ℕ := (g.group.getD c 0).toNat

/-- The columns as a fault table in the sense of `faults.hpp`. -/
def table (D : ℕ) : FaultTable g.size g.groups (Fin D) where
  rate := g.rate
  group c := ⟨g.groupOf c, Nat.lt_succ_of_le (g.group_le c)⟩
  flips c j := g.columns.flips c j

/-- The mean number of events in one shot. -/
noncomputable def mean : ℝ≥0 := ∑ c, g.rate c

/-- What the table `event` should draw. -/
noncomputable def columnLaw : PMF ℕ := (eventLaw g.rate g.some_rate).map Fin.val

/-- What the list `l` of events of one shot flips. -/
def flipsOf (D : ℕ) (l : List ℕ) (j : Fin D) : Bool :=
  xorList (fun c => g.columns.flips c j) (Model.keepFirst g.groupOf g.size [] l)

/-- **The law of `faults.hpp` as a stream of events**: a Poisson number of events with probabilities proportional to the
rates; of each group only the first counts. -/
theorem table_law (D : ℕ) : (g.table D).law = ((poissonPMF g.mean).bind (draws g.columnLaw)).map (g.flipsOf D) := by
  have h : events (g.table D).rate = (poissonPMF g.mean).bind (draws (eventLaw g.rate g.some_rate)) := by
    rw [events, dif_neg (show ∑ c, (g.table D).rate c ≠ 0 from g.some_rate)]; rfl
  rw [← events_table, h, PMF.map_bind, PMF.map_bind]
  simp only [columnLaw, ← draws_map, PMF.map_comp]
  congr 1
  funext n
  congr 1
  funext l j
  rw [Function.comp_apply, flipsOf, xorList_keepFirst g.groupOf g.size _ (g.null j) g.groups _ fun c _ => g.group_le c]
  simp only [List.filter_map, List.head?_map, xorList_map, firstFlip_map, table, Fin.ext_iff, Fin.val_zero,
    Fin.val_succ, Function.comp_def]

theorem chi2_columns_ne_top : chi2 g.event.law g.columnLaw ≠ ∞ :=
  chi2_table_ne_top g.event g.event_lo g.some_rate g.drawn

end EventTable

/-- `Sampler::Groups` in `sampler.hpp`: the columns in exclusive groups, for which `scaler_draw` also draws the number of
events of every shot. -/
structure Grouped (words : ℕ) extends EventTable words where
  /-- the table for the number of events in one shot -/
  count : Alias
  /-- `grouped_.group` has one entry for each column. -/
  group_eq : group.size = size
  /-- `Sampler::chunk` skips this stage if there are no groups. -/
  some_group : groups ≠ 0
  /-- Counts are stored in 32 bits. -/
  count_small : count.lo.toNat + 2 ^ 24 ≤ 2 ^ 32

namespace Grouped

variable {words : ℕ} (g : Grouped words)

/-- **The noise model** of the grouped columns, for one shot (`Groups.lean`). -/
noncomputable def noise (D : ℕ) : PMF (Fin D → Bool) := (g.table D).law

/-- What the stage flips in `n` shots, as a computation that reads random words. -/
def flips (n D : ℕ) : Reader (Fin n → Fin D → Bool) :=
  ((Reader.list g.count.pick n).bind fun ns => .lists g.event.pick ns).map fun ls i => g.flipsOf D (ls.getD i [])

theorem law_flips (n D : ℕ) :
    (g.flips n D).law = indep fun _ => (g.count.law.bind (draws g.event.law)).map (g.flipsOf D) := by
  rw [flips, Reader.law_map, Reader.law_bind, Reader.law_list]
  exact (congrArg _ (Reader.law_lists ..)).trans (draws_indep _ _ _ _)

theorem tv_shot (D : ℕ) : tv ((g.count.law.bind (draws g.event.law)).map (g.flipsOf D)) (g.noise D) ≤
    tv g.count.law (poissonPMF g.mean) + g.mean * tv g.event.law g.columnLaw := by
  rw [noise, g.table_law]
  exact (tv_map_le ..).trans (tv_events_le ..)

theorem close_shot (D : ℕ) : Close (tv g.count.law (poissonPMF g.mean)) (g.mean * (chi2 g.event.law g.columnLaw).toReal)
    ((g.count.law.bind (draws g.event.law)).map (g.flipsOf D)) (g.noise D) := by
  rw [noise, g.table_law]
  exact (close_events _ _ g.chi2_columns_ne_top).map _

end Grouped

/-! ### Coins and constant flips -/

/-- One table of coins, `Background::Coins` in `sampler.hpp`: `k` coins, each of which flips its bits with probability
1/2. Column `c` of the table is the XOR of the coins that are set in the binary number `c`. -/
structure Coins (words : ℕ) where
  /-- `c.pick`: `2^k` equal weights -/
  table : Alias
  /-- `c.columns` -/
  columns : Model.Columns
  /-- the output bits that coin `i` flips -/
  coin : Fin table.k → ℕ → Bool
  table_lo : table.lo = 0
  equal : ∀ c, weight table.slots c = if c < 2 ^ table.k then 2 ^ 40 else 0
  packed : Packed columns (2 ^ table.k) words
  subset : ∀ c < 2 ^ table.k, ∀ j, columns.flips c j = xorAll fun i : Fin table.k => c.testBit i && coin i j

namespace Coins

variable {words : ℕ} (c : Coins words)

/-- **The noise model** of the coins, for one shot. -/
noncomputable def noise (D : ℕ) : PMF (Fin D → Bool) := ScalerProb.coins fun i (j : Fin D) => c.coin i j

/-- What the stage flips in `n` shots, as a computation that reads random words: `scaler_draw` draws one column for each
shot. -/
def flips (n D : ℕ) : Reader (Fin n → Fin D → Bool) :=
  (Reader.list c.table.pick n).map fun l i j => c.columns.flips (l.getD i 0) j

/-- The table draws a uniformly random subset of the coins. -/
theorem law_table : c.table.law = (indep fun _ : Fin c.table.k => PMF.uniformOfFintype Bool).map Nat.ofBits := by
  classical
  ext n
  rw [Alias.law_apply, c.table_lo, UInt64.toNat_zero, if_pos (Nat.zero_le n), Nat.sub_zero, c.equal, PMF.map_apply]
  split_ifs with hn
  · have hx : n = Nat.ofBits fun i : Fin c.table.k => n.testBit i := by
      rw [Nat.ofBits_testBit, Nat.mod_eq_of_lt hn]
    refine Eq.trans ?_ (tsum_eq_single (fun i : Fin c.table.k => n.testBit i) fun x hne => if_neg fun h => hne ?_).symm
    · rw [if_pos hx, indep_apply]
      have := Alias.pow_mul_div_pow (a := 40) (b := c.table.k) rfl 1
      rw [mul_one, Nat.cast_one, Nat.cast_pow 2 (40 + _), Nat.cast_ofNat, Nat.add_comm] at this
      rw [this]
      simp [ENNReal.inv_pow]
    · funext i
      rw [h, Nat.testBit_ofBits_lt _ _ i.2]
  · rw [Nat.cast_zero, ENNReal.zero_div]
    exact (ENNReal.tsum_eq_zero.2 fun x => if_neg fun h => hn (by rw [h]; exact Nat.ofBits_lt_two_pow x)).symm

/-- The coins are exact: no error at all. -/
theorem law_flips (n D : ℕ) : (c.flips n D).law = indep fun _ => c.noise D := by
  rw [flips, Reader.law_map, Reader.law_list]
  refine (draws_indep _ _ (fun a (j : Fin D) => c.columns.flips a j) 0).trans ?_
  congr 1
  funext _
  rw [show (PMF.uniformOfFintype UInt64).map c.table.pick = c.table.law from rfl, law_table, PMF.map_comp, noise,
    ScalerProb.coins, ScalerProb.noise]
  congr 1
  funext x j
  rw [Function.comp_apply, c.subset _ (Nat.ofBits_lt_two_pow x)]
  congr 1
  funext i
  rw [Nat.testBit_ofBits_lt _ _ i.2]

end Coins

/-- Two stages after each other: the second one reads on where the first one has stopped, and what they flip is XORed. -/
def Reader.xor {n D : ℕ} (p q : Reader (Fin n → Fin D → Bool)) : Reader (Fin n → Fin D → Bool) :=
  p.bind fun x => q.map fun y i j => x i j ^^ y i j

theorem indep_conv {n D : ℕ} (P Q : Fin n → PMF (Fin D → Bool)) :
    (indep fun i => conv (P i) (Q i)) = (indep P).bind fun x => (indep Q).map fun y i j => x i j ^^ y i j := by
  simp only [conv, ← indep_bind]
  congr 1
  funext x
  exact (indep_map Q fun i y j => x i j ^^ y j).symm

/-- `Background` in `sampler.hpp`: what every sampler adds to every shot. -/
structure Background (words : ℕ) where
  /-- `coins_` -/
  coins : List (Coins words)
  /-- `constant_`: empty, or one row -/
  constant : Array UInt64

namespace Background

variable {words : ℕ} (b : Background words)

/-- **The noise model** of the background, for one shot. -/
noncomputable def noise (D : ℕ) : PMF (Fin D → Bool) :=
  b.coins.foldr (fun c P => conv (c.noise D) P) (PMF.pure fun j => Model.bit words b.constant 0 j)

/-- What `Background::add` flips in `n` shots, as a computation that reads random words. -/
def flips (n D : ℕ) : Reader (Fin n → Fin D → Bool) :=
  b.coins.foldr (fun c p => (c.flips n D).xor p) (.done fun _ j => Model.bit words b.constant 0 j)

theorem indep_pure {ι α : Type*} [Fintype ι] (a : α) : (indep fun _ : ι => PMF.pure a) = PMF.pure fun _ => a := by
  classical
  ext x
  simp [indep_apply, PMF.pure_apply, prod_ite_zero, funext_iff]

/-- The background is exact. -/
theorem law_flips (n D : ℕ) : (b.flips n D).law = indep fun _ => b.noise D := by
  unfold flips noise
  induction b.coins with
  | nil => exact (indep_pure _).symm
  | cons c cs ih =>
    rw [List.foldr_cons, List.foldr_cons, indep_conv, ← ih, ← c.law_flips, Reader.xor, Reader.law_bind]
    simp only [Reader.law_map]

end Background

end ScalerProb
