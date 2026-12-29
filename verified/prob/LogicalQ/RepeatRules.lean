import LogicalQ.RepeatRounds
import LogicalQ.CurveShare
/-!
# From the comparisons to the mean number of rounds

    𝔼[ rounds ] ≤ 5 − E₁ + 2·E₁² − 3·E₂

`Eₖ` is the probability that `k` comparisons in a row say *the same*.  Such an inequality has two parts.

1. For each word `z` of comparisons, the counter is at most a sum of whole multiples of `[ the comparisons in S are 0 ]`.  The kernel looks at all words.
2. Runs with a comparison between them are independent, so the probability of `[ the comparisons in S are 0 ]` is a product of such `Eₖ`.

`RepeatCalls.mean_le` and `RepeatCalls.le_mean` put them together, and `Runs.least` and `Runs.most` are their values when only two ends of each `Eₖ` are known.
A run that begins with the first round of all has probabilities of its own: `E′ₖ`.
-/
namespace LogicalQ
open Noise Noise.Spectrum Noise.Curves Noise.RoundMeans

/-! ## All words -/

/-- All lists of so many truth values -/
def allWords : ℕ → List (List Bool)
  | 0 => [[]]
  | N + 1 => (allWords N).flatMap fun z => [false :: z, true :: z]
theorem mem_allWords : ∀ z : List Bool, z ∈ allWords z.length
  | [] => List.mem_singleton.2 rfl
  | b :: z => List.mem_flatMap.2 ⟨z, mem_allWords z, by cases b <;> simp⟩

/-- A sum of whole multiples `α·[ the comparisons in S are 0 ]` -/
abbrev Parts := List (ℤ × List Bool)
def Parts.count (c : Parts) (z : List Bool) : ℤ := (c.map fun a => a.1 * if allZero a.2 z then 1 else 0).sum
/-- Whole multiples of products of `Eₖ` -/
abbrev Runs := List (ℤ × List (Bool × ℕ))
def Parts.runs (c : Parts) : Runs := c.map fun a => (a.1, RoundMeans.runs true 0 a.2)

/-- **For each word**, the counter is at most this sum, or at least. -/
def Until.within (u : Until) (M : ℕ) (few many : Parts) : Bool :=
  few.all (fun a => Nat.beq a.2.length M) && many.all (fun a => Nat.beq a.2.length M) && (allWords M).all fun z => let n : ℤ := u.count [] z; decide (few.count z ≤ n) && decide (n ≤ many.count z)

/-- `Eₖ` is the probability that `k` comparisons in a row say *equal*, and `E′ₖ` is that of the first `k` of all. -/
def runName (k : Bool × ℕ) : String := s!"E{if k.1 then "′" else ""}{String.ofList ((toString k.2).toList.map fun c => ("₀₁₂₃₄₅₆₇₈₉".toList).getD (c.toNat - '0'.toNat) '?')}"
namespace Runs
variable {K : Type*} [Field K]
/-- `5 − E₁ + 2·E₁² − 3·E₂` -/
def text (q : Runs) : String := String.join (q.zipIdx.map fun x =>
  let a := x.1.1.natAbs
  let parts := (x.1.2.dedup).map fun k => runName k ++ (match x.1.2.count k with | 1 => "" | 2 => "²" | 3 => "³" | 4 => "⁴" | _ => "?")
  let one := "·".intercalate (if a = 1 && !parts.isEmpty then parts else toString a :: parts)
  if x.2 = 0 then (if x.1.1 < 0 then "−" else "") ++ one else (if x.1.1 < 0 then " − " else " + ") ++ one)
#guard text [(5, []), (-1, [(false, 1)]), (2, [(false, 1), (false, 1)]), (-3, [(false, 2)]), (1, [(false, 1), (true, 1)])] = "5 − E₁ + 2·E₁² − 3·E₂ + E₁·E′₁"
def value (f : Bool × ℕ → K) (q : Runs) : K := (q.map fun a => (a.1 : K) * (a.2.map f).prod).sum

/-- One more summand: the same products come together. -/
def add (a : ℤ × List (Bool × ℕ)) : Runs → Runs
  | [] => [a]
  | b :: q => if b.2 = a.2 then (b.1 + a.1, b.2) :: q else b :: add a q
def order (a b : Bool × ℕ) : Bool := Nat.ble (2 * a.2 + a.1.toNat) (2 * b.2 + b.1.toNat)
/-- The sum with each product once -/
def collect : Runs → Runs
  | [] => []
  | a :: q => add (a.1, a.2.insertionSort (order · ·)) (collect q)
/-- They are the same sum. -/
def sameAs (q q' : Runs) : Bool := ((collect q).filter fun a => decide (a.1 ≠ 0)).isPerm q'

theorem value_add (f : Bool × ℕ → K) (a : ℤ × List (Bool × ℕ)) : ∀ q : Runs, value f (add a q) = a.1 * (a.2.map f).prod + value f q
  | [] => by simp [add, value]
  | b :: q => by
    have ih := value_add f a q
    unfold value at ih ⊢
    rw [add]; split_ifs with h
    · simp only [List.map_cons, List.sum_cons, h]; push_cast; ring
    · simp only [List.map_cons, List.sum_cons, ih]; ring
theorem value_collect (f : Bool × ℕ → K) : ∀ q : Runs, value f (collect q) = value f q
  | [] => rfl
  | a :: q => by
    rw [collect, value_add, value_collect f q]
    show _ * ((a.2.insertionSort _).map f).prod + _ = _
    rw [((List.perm_insertionSort _ a.2).map f).prod_eq]
    simp [value]
theorem value_filter (f : Bool × ℕ → K) (q : Runs) : value f (q.filter fun a => decide (a.1 ≠ 0)) = value f q := by
  induction q with
  | nil => rfl
  | cons a q ih =>
    unfold value at ih ⊢
    by_cases h : a.1 = 0 <;> simp_all
theorem value_same (f : Bool × ℕ → K) {q q' : Runs} (h : sameAs q q' = true) : value f q = value f q' := by
  rw [← value_collect, ← value_filter]
  exact ((List.isPerm_iff.1 h).map _).sum_eq

/-- The smallest value, if each `Eₖ` is between `lo` and `hi` -/
def least (lo hi : Bool × ℕ → K) (q : Runs) : K := (q.map fun a => (a.1 : K) * (a.2.map (if 0 ≤ a.1 then lo else hi)).prod).sum
theorem least_le {K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K] {lo hi f : Bool × ℕ → K} {q : Runs} (known : ∀ a ∈ q, ∀ k ∈ a.2, 0 ≤ lo k ∧ lo k ≤ f k ∧ f k ≤ hi k) :
    q.least lo hi ≤ q.value f ∧ q.value f ≤ q.least hi lo := by
  have both : ∀ l : List (Bool × ℕ), (∀ k ∈ l, 0 ≤ lo k ∧ lo k ≤ f k ∧ f k ≤ hi k) → 0 ≤ (l.map lo).prod ∧ (l.map lo).prod ≤ (l.map f).prod ∧ (l.map f).prod ≤ (l.map hi).prod := by
    intro l
    induction l with
    | nil => intro _; simp
    | cons k l ih =>
      intro h
      obtain ⟨⟨h1, h2, h3⟩, h⟩ := List.forall_mem_cons.1 h
      obtain ⟨i1, i2, i3⟩ := ih h
      simp only [List.map_cons, List.prod_cons]
      exact ⟨mul_nonneg h1 i1, mul_le_mul h2 i2 i1 (h1.trans h2), mul_le_mul h3 i3 (i1.trans i2) ((h1.trans h2).trans h3)⟩
  induction q with
  | nil => simp [least, value]
  | cons a q ih =>
    obtain ⟨h, rest⟩ := List.forall_mem_cons.1 known
    obtain ⟨-, b2, b3⟩ := both a.2 h
    have ih := ih rest
    simp only [least, value, List.map_cons, List.sum_cons] at ih ⊢
    split_ifs with s
    · have s : (0 : K) ≤ a.1 := by exact_mod_cast s
      exact ⟨add_le_add (mul_le_mul_of_nonneg_left b2 s) ih.1, add_le_add (mul_le_mul_of_nonneg_left b3 s) ih.2⟩
    · have s : (a.1 : K) ≤ 0 := by exact_mod_cast (not_le.1 s).le
      exact ⟨add_le_add (mul_le_mul_of_nonpos_left b3 s) ih.1, add_le_add (mul_le_mul_of_nonpos_left b2 s) ih.2⟩
end Runs

/-! ## From the words to the products -/

namespace Parts
variable {D M : ℕ} {R : Shares} {x : ℝ}
theorem count_cast (c : Parts) (z : List Bool) : (c.count z : ℝ) = (c.map fun a => (a.1 : ℝ) * if allZero a.2 z then 1 else 0).sum := by
  induction c with
  | nil => simp [count]
  | cons a c ih =>
    unfold count at ih ⊢
    rw [List.map_cons, List.sum_cons, List.map_cons, List.sum_cons, Int.cast_add, ih]
    congr 1; push_cast; split_ifs <;> simp
/-- **The mean of such a sum** -/
theorem mean (two : TwoRounds D R) {c : Parts} (long : ∀ a ∈ c, a.2.length = M) : G D R x M (fun z => (c.count z : ℝ)) 0 = c.runs.value (RoundMeans.P D R x) := by
  simp only [count_cast]
  rw [G_sum c (fun a => (a.1 : ℝ)) fun a z => if allZero a.2 z then (1 : ℝ) else 0]
  unfold runs Runs.value
  rw [List.map_map]
  refine congrArg _ (List.map_congr_left fun a ha => ?_)
  show _ = (a.1 : ℝ) * ((RoundMeans.runs true 0 a.2).map (RoundMeans.P D R x)).prod
  rw [← allZero_runs two, V, long a ha]
end Parts

/-- Each error is about its round and the next one, and all probabilities are at most 1 up to the largest value `α/β` of the parameter. -/
def Noise.Shares.fair (D L α β : ℕ) (R : Shares) : Bool := Nat.blt 0 L && Nat.blt 0 β && R.all fun r => (r.all fun a => Nat.blt a.1 (2 ^ (2 * D))) && Nat.ble (Curves.rate r * α) (L * β)

namespace RepeatCalls
variable {m : ℕ} {e : RepeatCalls m} {turn : Straight} {start : SignSums} {reads : ℕ × List (List ℕ)} {R : Shares} {x : String} {L c α β M : ℕ} {V : Values}

/-- **The mean number of rounds is between two sums of products.** -/
theorem mean_words (flow : e.flows turn start reads R x L c α β M = true) (hM : 0 < M) (limit : e.most = M + 1) (fair : R.fair reads.2.length L α β = true) {few many : Parts} (within : e.rule.within M few many = true)
    {q q' : Runs} (few_is : few.runs.sameAs q = true) (many_is : many.runs.sameAs q' = true) (fits : e.call.data.Fits V) (value : (e.call.noise.values V).number x = V.number x)
    (inside : 0 ≤ V.number x ∧ V.number x ≤ α / β) {ψ : ScalerCore.Clifford.State} (hψ : (start.at 0 []).Of m ψ) :
    q.value (RoundMeans.P reads.2.length R (V.number x / L)) ≤ (e.loop turn (start.at 0 []).length reads).rounds ⟨e.call.noise, List.range m, m, start.at 0 []⟩ V ψ ∧
      (e.loop turn (start.at 0 []).length reads).rounds ⟨e.call.noise, List.range m, m, start.at 0 []⟩ V ψ ≤ q'.value (RoundMeans.P reads.2.length R (V.number x / L)) := by
  simp only [Noise.Shares.fair, Bool.and_eq_true, Nat.blt_eq, List.all_eq_true, Nat.ble_eq] at fair
  obtain ⟨⟨L₀, β₀⟩, fair⟩ := fair
  have L' : (0 : ℝ) < L := Nat.cast_pos.2 L₀
  have β' : (0 : ℝ) < β := Nat.cast_pos.2 β₀
  have two : TwoRounds reads.2.length R := fun r hr => (fair r hr).1
  have small : ∀ r ∈ R, Curves.rate r * (V.number x / L) ≤ 1 := fun r hr => by
    have h : (Curves.rate r : ℝ) * α ≤ L * β := by exact_mod_cast (fair r hr).2
    calc (Curves.rate r : ℝ) * (V.number x / L) ≤ Curves.rate r * (α / β / L) := by gcongr; exact inside.2
      _ = Curves.rate r * α / (L * β) := by field_simp
      _ ≤ 1 := (div_le_one (by positivity)).2 h
  simp only [Until.within, Bool.and_eq_true, List.all_eq_true, Nat.beq_eq, decide_eq_true_eq] at within
  obtain ⟨⟨long, long'⟩, all⟩ := within
  rw [rounds_mean flow hM limit fits value inside hψ, ← Runs.value_same _ few_is, ← Runs.value_same _ many_is, ← Parts.mean two long, ← Parts.mean two long']
  have x0 : 0 ≤ V.number x / L := div_nonneg inside.1 L'.le
  exact ⟨G_mono x0 small fun z hz => by exact_mod_cast (all z (hz ▸ mem_allWords z)).1, G_mono x0 small fun z hz => by exact_mod_cast (all z (hz ▸ mem_allWords z)).2⟩
end RepeatCalls

/-! ## The probability of a run, for every p -/

/-- Only the number of bits counts here. -/
def runFound (N : ℕ) : Found where
  given := []
  asked := { bits := List.replicate N [], parts := [], event := .unequal 0 }
  operators := []
  places := []
  errors := 0
  parts := 0
  parameter := ""
  most := (0, 1)
  graph := default

theorem runTable_low (D : ℕ) (R : Shares) (k : Bool × ℕ) : ∀ r ∈ runTable D R k, ∀ a ∈ r, a.1 < 2 ^ (D * k.2) := by
  intro r hr a ha
  have mods {φ : ℕ → ℕ} (h : ∀ v, φ v < 2 ^ (D * k.2)) (hr : r ∈ moved φ R) : a.1 < 2 ^ (D * k.2) := by
    obtain ⟨r', -, rfl⟩ := List.mem_map.1 hr
    obtain ⟨b, -, rfl⟩ := List.mem_map.1 ha
    exact h _
  rw [runTable, List.mem_append] at hr
  rcases hr with hr | hr
  · split_ifs at hr
    · cases hr
    · exact mods (fun v => Nat.mod_lt _ (by positivity)) hr
  · obtain ⟨u, -, hr⟩ := List.mem_flatMap.1 hr
    exact mods (fun v => Nat.mod_lt _ (by positivity)) hr

section
variable {n : ℕ} {e : Experiment n} {c : Curved} {V : Values} {D N : ℕ} {R : Shares} {k : Bool × ℕ} {s w t y v b B Y : ℕ} {steps : List Spectrum.Step} {ms T : List ℕ}

/-- **What a run has to do with its table** -/
theorem run_zeros (run : c.shares = runTable D R k) (p : ℝ) : RoundMeans.P D R (p / c.L) k = c.zeros (D * k.2) p := by
  rw [P_table, ← run]; exact (Curved.zeros_eq (N := D * k.2) (run ▸ runTable_low D R k) p).symm

/-- **H-digits** for a run, by the kernel -/
theorem H_run_digits {X : ℕ} (run : c.shares = runTable D R k) (L₀ : 0 < c.L) (places : matched c.shares steps ms = true)
    (counted : tally c.units ((seen c.shares).map (kindOf (c.units.map (·.1)))) = true) (small : smaller X c.units = true) (unit : X = c.L * c.P)
    (inside : fitsAll (D * k.2) X t steps 0 = true) (sizes : (Nat.beq N (Nat.add (halves steps) (Nat.mul b T.length)) && Nat.beq B (Nat.pow 2 b)) = true)
    (room : (Nat.blt 0 N && Nat.blt N v && roomyAll v N B steps 0) = true) (digits : LeadsB v N B steps 0 1 0 Y) (are : reads b (halves steps) c.units T Y = true) :
    (CurveFact.numbers T).Holds e (runFound (D * k.2)) c V := by
  subst unit
  refine ⟨_, zeros_numbers places counted inside sizes room digits are, ?_⟩
  have := zeros_series (D := D * k.2) counted small
  refine (congrArg (fun g => Curve g _ _ _ _) (funext fun x => ?_)).mp this
  rw [show (runFound (D * k.2)).asked.bits.length = D * k.2 from List.length_replicate, Curved.zeros_eq (N := D * k.2) (run ▸ runTable_low D R k), mul_div_cancel_left₀ _ (Nat.cast_ne_zero.2 L₀.ne')]

/-- **H-top** for a run, by the kernel -/
theorem H_run_top {X : ℕ} (run : c.shares = runTable D R k) (places : matched c.shares steps ms = true) (unit : X = c.L * c.P)
    (numbers : (Nat.blt (Nat.add s t) w && Nat.ble s t && Nat.blt 0 t && Nat.blt 0 X && fitsAll (D * k.2) X t steps 0) = true)
    (value : Leads w t steps 0 (2 ^ s) 0 y) {q : ℕ × ℕ} (le : Nat.ble (Nat.mul (Nat.add y (Nat.mul 2 steps.length)) (Nat.pow 10 q.2)) (Nat.mul q.1 (Nat.pow 2 s)) = true) :
    (CurveFact.top (.num q.1 q.2)).Holds e (runFound (D * k.2)) c V := by
  subst unit
  show c.zeros (runFound (D * k.2)).asked.bits.length _ ≤ (q.1 : ℝ) / 10 ^ q.2
  rw [show (runFound (D * k.2)).asked.bits.length = D * k.2 from List.length_replicate, Curved.zeros_eq (N := D * k.2) (run ▸ runTable_low D R k), div_div, show (c.P : ℝ) * c.L = (c.L * c.P : ℕ) by push_cast; ring]
  refine (zeros_at places numbers value).trans ?_
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  exact_mod_cast Nat.le_of_ble_eq_true le

/-- Both ends of a run: they are at least 0. -/
theorem run_between (run : c.shares = runTable D R k) {low high : List (ℕ × ℕ)} (L₀ : 0 < c.L) (kinds : kindsAre c.L c.kinds c.units = true) (small : smaller (c.L * c.P) c.units = true) (inside : 0 ≤ V.number c.x ∧ V.number c.x ≤ 1 / c.P)
    (ends : (CurveFact.often .ge (.curve c.x c.kinds low)).Holds e (runFound (D * k.2)) c V ∧ (CurveFact.often .le (.curve c.x c.kinds high)).Holds e (runFound (D * k.2)) c V) :
    0 ≤ (Rate.curve c.x c.kinds low).at V ∧ (Rate.curve c.x c.kinds low).at V ≤ RoundMeans.P D R (V.number c.x / c.L) k ∧ RoundMeans.P D R (V.number c.x / c.L) k ≤ (Rate.curve c.x c.kinds high).at V := by
  rw [run_zeros run]
  have ends := ends
  simp only [CurveFact.Holds, Sign.Holds, show (runFound (D * k.2)).asked.bits.length = D * k.2 from List.length_replicate] at ends
  refine ⟨?_, ends.1, ends.2⟩
  rw [Rate.curve_at L₀ kinds]
  refine mul_nonneg (List.prod_nonneg fun a ha => ?_) (decimals_nonneg inside.1 _)
  obtain ⟨κ, hκ, rfl⟩ := List.mem_map.1 ha
  simp only [smaller, Bool.and_eq_true, Nat.blt_eq, List.all_eq_true] at small
  have L' : (0 : ℝ) < c.L := Nat.cast_pos.2 L₀
  have P' : (0 : ℝ) < c.P := Nat.cast_pos.2 (Nat.pos_of_mul_pos_left small.1)
  refine pow_nonneg (sub_nonneg.2 ?_) _
  calc (κ.1 : ℝ) * (V.number c.x / c.L) ≤ κ.1 * (1 / c.P / c.L) := by gcongr; exact inside.2
    _ = κ.1 / (c.L * c.P) := by field_simp
    _ ≤ 1 := (div_le_one (by positivity)).2 (by exact_mod_cast (small.2 κ hκ).le)
end
end LogicalQ
