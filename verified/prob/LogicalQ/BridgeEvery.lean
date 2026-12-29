import LogicalQ.BridgeOrder
import LogicalQ.LightestSure
/-!
# One theorem for a memory: every number of rounds `n`, every `p`, and every decoder that answers with a lightest set

`Every` has the program, the noise and the numbers of the ends for one distance, and `Every.holds` is the theorem.  The ends are formulas with the names `n` and `p`:

    (1 − (1 − 2·A)^m)/2  ≤  ℙ[ c ≠ L ]  ≤  (n + 1)·p^h·(a₀ + a₁·p + …)        for every n ≥ 1
    ℙ[ c ≠ L ]  ≤  p^h·((n + 1)·(a₀ + a₁·p + …) − (m₀ + m₁·p + …))            for every n ≥ s, where s is 3 or 4
    Q·p^h·(S·(n + 1) − M)  ≤  ℙ[ c ≠ L ]                                     for every n ≥ d

The kernel checks three parts of the program and three counts, whatever `n` is.
-/
set_option linter.dupNamespace false
namespace LogicalQ
open Noise (Asked Values Terms Laps ReadsAs Matches Sign Rate Model Data)
open LerProof (otherBit)
open LerProof.Memory (Weights Reach Counted Curve heavy)
open LerProof.Memory.Ways (Windowed Least calm)
variable {n : ℕ}

/-! ## Formulas with names -/

namespace Noise
/-- A formula with other formulas for some of its names -/
def Rate.fill (f : String → Option Rate) : Rate → Rate
  | .name x => (f x).getD (.name x)
  | .neg a => .neg (a.fill f)
  | .add a b => .add (a.fill f) (b.fill f)
  | .sub a b => .sub (a.fill f) (b.fill f)
  | .mul a b => .mul (a.fill f) (b.fill f)
  | .div a b => .div (a.fill f) (b.fill f)
  | .pow a b => .pow (a.fill f) (b.fill f)
  | .sqrt a => .sqrt (a.fill f)
  | .exp a => .exp (a.fill f)
  | .max a b => .max (a.fill f) (b.fill f)
  | .min a b => .min (a.fill f) (b.fill f)
  | .same a => .same (a.fill f)
  | .num a b => .num a b
  | .entry t qs => .entry t qs
end Noise
open Noise.Rate in
/-- A whole number -/
def whole (k : ℕ) : Rate := num k 0

/-- A number with few digits: `6158` with one digit behind the point is 615.8, and `1008` with three of them, times `10⁵`, is 1.008·10⁵. -/
structure Short where
  digits : ℕ
  places : ℕ := 0
  power : ℕ := 0
namespace Short
def value (s : Short) : ℚ := s.digits / 10 ^ s.places * 10 ^ s.power
def rate (s : Short) : Rate := if s.power = 0 then .num s.digits s.places else .mul (.num s.digits s.places) (.pow (whole 10) (whole s.power))
theorem at_ (s : Short) (V : Values) : s.rate.at V = s.value := by
  unfold rate value
  split
  · next h => rw [h]; simp [Rate.at]
  · simp only [Rate.at, whole]; push_cast; rw [pow_zero, div_one, div_one, Real.rpow_natCast]
end Short

/-- **The numbers of the ends** for the distance `d` -/
structure Ends where
  distance : ℕ
  /-- The largest p is `top.1 / top.2`. -/
  top : ℕ × ℕ
  /-- `a₀, a₁, …` of the upper end -/
  coefficients : List Short
  /-- `m₀, m₁, …`: what the ways that leave the memory at its first or last round have too much, from `short` rounds on -/
  leaving : List Short
  short : ℕ
  /-- `S` and `M` of the lower end from `distance` rounds on -/
  sets : Short × Short
  /-- One window has so many rounds, and one more layer. -/
  window : ℕ
  /-- `A = (1 − 4p/15)^four·(1 − 10p/15)^ten·p^h·(first − second·p)` -/
  four : ℕ
  ten : ℕ
  first : Short
  second : Short
namespace Ends
variable (E : Ends)
def half : ℕ := (E.distance + 1) / 2
def p : Rate := .name "p"
def one : Rate := whole 1
/-- `n + 1` -/
def layers : Rate := .add (.name "n") one
/-- `(1 − k·p/15)` -/
def quiet (k : ℕ) : Rate := .sub one (.div (.mul (whole k) p) (whole 15))
def ph : Rate := .pow p (whole E.half)
/-- `a₀ + a₁·p + a₂·p² + …`, from `aᵢ` on -/
def sum : ℕ → Rate → List Short → Rate
  | _, x, [] => x
  | i, x, a :: as => sum (i + 1) (.add x (.mul a.rate (if i = 1 then p else .pow p (whole i)))) as
def poly : List Short → Rate
  | [] => whole 0
  | a :: as => sum 1 a.rate as
/-- `(n + 1)·p^h·U` -/
def high : Rate := .mul (.mul layers E.ph) (.name "U")
/-- `p^h·((n + 1)·U − V)` -/
def inside : Rate := .mul E.ph (.sub (.mul layers (.name "U")) (.name "V"))
/-- `a₀ + a₁·p + …` -/
def U : Rate := poly E.coefficients
/-- `m₀ + m₁·p + …` -/
def V : Rate := poly E.leaving
/-- `(1 − (1 − 2·A)^m)/2` -/
def low : Rate := .div (.sub one (.pow (.sub one (.mul (whole 2) (.name "A"))) (.name "m"))) (whole 2)
/-- `Q·p^h·(S·(n + 1) − M)` -/
def sure : Rate := .mul (.mul (.name "Q") E.ph) (.sub (.mul E.sets.1.rate layers) E.sets.2.rate)
def A : Rate := .mul (.mul (.mul (.pow (quiet 4) (whole E.four)) (.pow (quiet 10) (whole E.ten))) E.ph) (.sub E.first.rate (.mul E.second.rate p))
/-- `k·n`, or `k·n + e` -/
def times (k : ℕ) (e : ℕ := 0) : Rate := if e = 0 then .mul (whole k) (.name "n") else .add (.mul (whole k) (.name "n")) (whole e)
/-- **How likely it is at least that nothing else happens**: `calm` of LerProof -/
def Q : Rate :=
  let d := E.distance
  .mul (.mul (.mul (.mul (.pow (.sub one (.pow (.div (.mul (whole 8) p) (whole 15)) (whole 2))) (times (4 * d * (d - 1)))) (.pow (.sub one p) (times (d ^ 2 - 1))))
    (.pow (.sub one (.div (.mul (whole 2) p) (whole 5))) (whole (2 * d ^ 2)))) (.pow (quiet 4) (times ((d - 1) * (11 * d - 1))))) (.pow (.sub one (.div (.mul (whole 2) p) (whole 3))) (times (d ^ 2 + 6 * d - 2) (d ^ 2)))
/-- The names of the formulas, for `r` rounds: `m = ⌊(r + 1)/(window + 1)⌋` -/
def at_ (r : ℕ) (x : String) : Option Rate := if x = "n" then some (whole r) else if x = "m" then some (whole ((r + 1) / (E.window + 1))) else none
def names (x : String) : Option Rate := if x = "A" then some E.A else if x = "Q" then some E.Q else if x = "U" then some E.U else if x = "V" then some E.V else none
/-- **The ends for `r` rounds** -/
def ends (r : ℕ) : List (Sign × Rate) := [(.ge, (low.fill E.names).fill (E.at_ r)), (.le, (E.high.fill E.names).fill (E.at_ r))] ++
  (if E.short ≤ r then [(.le, (E.inside.fill E.names).fill (E.at_ r))] else []) ++
  if E.distance ≤ r then [(.ge, (E.sure.fill E.names).fill (E.at_ r))] else []
end Ends

/-- `calm(p, r)·p^h·(u·(r + 1) − v)` -/
noncomputable def curveSure (d : ℕ) (u v : ℚ) (r : ℕ) (p : ℝ) : ℝ :=
  (1 - (8 * p / 15) ^ 2) ^ (4 * d * (d - 1) * r) * (1 - p) ^ ((d ^ 2 - 1) * r) * (1 - 2 * p / 5) ^ (2 * d ^ 2) *
    ((1 - 4 * p / 15) ^ ((d - 1) * (11 * d - 1) * r) * (1 - 2 * p / 3) ^ ((d ^ 2 + 6 * d - 2) * r + d ^ 2)) * (p ^ ((d + 1) / 2) * (u * (r + 1) - v))
theorem curveSure_continuous (d : ℕ) (u v : ℚ) (r : ℕ) : Continuous (curveSure d u v r) := by unfold curveSure; fun_prop

/-- `p^h·((r + 1)·(a₀ + a₁·p + …) − (m₀ + m₁·p + …))` -/
noncomputable def curveInside (h : ℕ) (as ms : List ℚ) (r : ℕ) (p : ℝ) : ℝ := p ^ h * ((r + 1) * LogicalQ.poly as p - LogicalQ.poly ms p)
theorem curveInside_continuous (h : ℕ) (as ms : List ℚ) (r : ℕ) : Continuous (curveInside h as ms r) :=
  (continuous_id.pow h).mul ((continuous_const.mul (poly_continuous as)).sub (poly_continuous ms))

/-! ## Their values -/

/-- The values of the names, if some of them stand for formulas -/
noncomputable def Noise.Values.filled (V : Values) (f : String → Option Rate) : Values := { V with number := fun x => ((f x).map (·.at V)).getD (V.number x) }
theorem Noise.Rate.qubit_filled (V : Values) (f : String → Option Rate) : ∀ q : Noise.Qubit, q.at (V.filled f) = q.at V
  | .name _ => rfl
  | .num _ => rfl
  | .entry t q => by simp only [Noise.Qubit.at, qubit_filled V f q]; rfl
theorem Noise.Rate.fill_at (V : Values) (f : String → Option Rate) : ∀ r : Rate, (r.fill f).at V = r.at (V.filled f)
  | .num _ _ => rfl
  | .name x => by simp only [Rate.fill, Rate.at, Values.filled]; cases f x <;> rfl
  | .entry t qs => by simp only [Rate.fill, Rate.at, qubit_filled]; rfl
  | .neg a => by simp only [Rate.fill, Rate.at, fill_at V f a]
  | .add a b => by simp only [Rate.fill, Rate.at, fill_at V f a, fill_at V f b]
  | .sub a b => by simp only [Rate.fill, Rate.at, fill_at V f a, fill_at V f b]
  | .mul a b => by simp only [Rate.fill, Rate.at, fill_at V f a, fill_at V f b]
  | .div a b => by simp only [Rate.fill, Rate.at, fill_at V f a, fill_at V f b]
  | .pow a b => by simp only [Rate.fill, Rate.at, fill_at V f a, fill_at V f b]
  | .sqrt a => by simp only [Rate.fill, Rate.at, fill_at V f a]
  | .exp a => by simp only [Rate.fill, Rate.at, fill_at V f a]
  | .max a b => by simp only [Rate.fill, Rate.at, fill_at V f a, fill_at V f b]
  | .min a b => by simp only [Rate.fill, Rate.at, fill_at V f a, fill_at V f b]
  | .same a => by simp only [Rate.fill, Rate.at, fill_at V f a]

namespace Ends
variable {E : Ends} {V : Values} {r : ℕ}

theorem whole_at (k : ℕ) : (whole k).at V = k := by simp [whole, Rate.at]
theorem mul_at (a b : Rate) : (Rate.mul a b).at V = a.at V * b.at V := rfl
theorem sub_at (a b : Rate) : (Rate.sub a b).at V = a.at V - b.at V := rfl
theorem div_at (a b : Rate) : (Rate.div a b).at V = a.at V / b.at V := rfl
theorem p_at : p.at V = V.number "p" := rfl
theorem one_at : one.at V = 1 := by rw [one, whole_at, Nat.cast_one]
theorem pow_at (a : Rate) (k : ℕ) : (Rate.pow a (whole k)).at V = a.at V ^ k := by rw [Rate.at, whole_at, Real.rpow_natCast]
theorem quiet_at (k : ℕ) : (quiet k).at V = 1 - k * V.number "p" / 15 := by simp only [quiet, one, p, Rate.at, whole_at]; norm_num
theorem ph_at : E.ph.at V = V.number "p" ^ ((E.distance + 1) / 2) := pow_at _ _
theorem layers_at (h : V.number "n" = r) : layers.at V = r + 1 := by simp only [layers, one, Rate.at, whole_at, h]; norm_num
theorem times_at (h : V.number "n" = r) (k e : ℕ) : (times k e).at V = (k * r + e : ℕ) := by
  unfold times
  split <;> simp only [Rate.at, whole_at, h] <;> push_cast <;> simp_all
theorem power_at (a : Rate) (h : V.number "n" = r) (k e : ℕ) : (Rate.pow a (times k e)).at V = a.at V ^ (k * r + e) := by rw [Rate.at, times_at h, Real.rpow_natCast]

theorem sum_at : ∀ (as : List Short) (i : ℕ) (x : Rate), 0 < i → (sum i x as).at V = x.at V + V.number "p" ^ i * LogicalQ.poly (as.map Short.value) (V.number "p")
  | [], _, _, _ => by simp [sum, LogicalQ.poly]
  | a :: as, i, x, hi => by
    rw [sum, sum_at as (i + 1) _ (by omega), List.map_cons, LogicalQ.poly]
    have : (if i = 1 then p else .pow p (whole i)).at V = V.number "p" ^ i := by
      split
      · next h => rw [h, pow_one]; rfl
      · exact pow_at _ _
    simp only [Rate.at, this, Short.at_]; ring
theorem poly_at (as : List Short) : (poly as).at V = LogicalQ.poly (as.map Short.value) (V.number "p") := by
  cases as with
  | nil => simp [poly, whole, Rate.at, LogicalQ.poly]
  | cons a as => rw [poly, sum_at as 1 _ (by omega), Short.at_, List.map_cons, LogicalQ.poly, pow_one]

theorem U_at : E.U.at V = LogicalQ.poly (E.coefficients.map Short.value) (V.number "p") := poly_at _
theorem V_at : E.V.at V = LogicalQ.poly (E.leaving.map Short.value) (V.number "p") := poly_at _
theorem high_at (h : V.number "n" = r) : E.high.at V = (r + 1) * (V.number "p" ^ ((E.distance + 1) / 2) * V.number "U") := by
  rw [high, mul_at, mul_at, layers_at h, ph_at, mul_assoc]; rfl
theorem inside_at (h : V.number "n" = r) : E.inside.at V = V.number "p" ^ ((E.distance + 1) / 2) * ((r + 1) * V.number "U" - V.number "V") := by
  rw [inside, mul_at, sub_at, mul_at, layers_at h, ph_at]; rfl
theorem A_at : E.A.at V = (1 - 4 * V.number "p" / 15) ^ E.four * (1 - 10 * V.number "p" / 15) ^ E.ten * (V.number "p" ^ ((E.distance + 1) / 2) * (E.first.value - E.second.value * V.number "p")) := by
  simp only [A, mul_at, sub_at, pow_at, quiet_at, ph_at, Short.at_, p_at]; push_cast; ring
theorem low_at {k : ℕ} (h : V.number "m" = k) : low.at V = (1 - (1 - 2 * V.number "A") ^ k) / 2 := by
  simp only [low, one, Rate.at, whole_at, h, Real.rpow_natCast]; norm_num
theorem Q_at (h : V.number "n" = r) : E.Q.at V * (V.number "p" ^ ((E.distance + 1) / 2) * (E.sets.1.value * (r + 1) - E.sets.2.value)) = curveSure E.distance E.sets.1.value E.sets.2.value r (V.number "p") := by
  unfold Q curveSure
  simp only [mul_at, sub_at, div_at, power_at _ h, pow_at, quiet_at, one_at, whole_at, p_at, Nat.add_zero]
  push_cast; ring
theorem sure_at (h : V.number "n" = r) : E.sure.at V = V.number "Q" * (V.number "p" ^ ((E.distance + 1) / 2) * (E.sets.1.value * (r + 1) - E.sets.2.value)) := by
  simp only [sure, Rate.at, ph_at, layers_at h, Short.at_]; ring

/-- **The ends for `r` rounds are the ends of LerProof.** -/
theorem ends_at (E : Ends) (V : Values) (r : ℕ) : ∀ b ∈ E.ends r, (b.1 = .ge ∧ b.2.at V = curveLow ((E.distance + 1) / 2) E.four E.ten E.window E.first.value E.second.value r (V.number "p")) ∨
    (b.1 = .le ∧ b.2.at V = curveHigh ((E.distance + 1) / 2) (E.coefficients.map Short.value) r (V.number "p")) ∨
    (b.1 = .le ∧ E.short ≤ r ∧ b.2.at V = curveInside ((E.distance + 1) / 2) (E.coefficients.map Short.value) (E.leaving.map Short.value) r (V.number "p")) ∨
    (b.1 = .ge ∧ E.distance ≤ r ∧ b.2.at V = curveSure E.distance E.sets.1.value E.sets.2.value r (V.number "p")) := by
  have n₁ : (V.filled (E.at_ r)).number "n" = r := whole_at (V := V) r
  have m₁ : (V.filled (E.at_ r)).number "m" = ((r + 1) / (E.window + 1) : ℕ) := whole_at (V := V) _
  have p₁ : (V.filled (E.at_ r)).number "p" = V.number "p" := rfl
  have n₂ : ((V.filled (E.at_ r)).filled E.names).number "n" = r := n₁
  have m₂ : ((V.filled (E.at_ r)).filled E.names).number "m" = ((r + 1) / (E.window + 1) : ℕ) := m₁
  have p₂ : ((V.filled (E.at_ r)).filled E.names).number "p" = V.number "p" := rfl
  have A₂ : ((V.filled (E.at_ r)).filled E.names).number "A" = E.A.at (V.filled (E.at_ r)) := rfl
  have Q₂ : ((V.filled (E.at_ r)).filled E.names).number "Q" = E.Q.at (V.filled (E.at_ r)) := rfl
  have U₂ : ((V.filled (E.at_ r)).filled E.names).number "U" = E.U.at (V.filled (E.at_ r)) := rfl
  have V₂ : ((V.filled (E.at_ r)).filled E.names).number "V" = E.V.at (V.filled (E.at_ r)) := rfl
  intro b hb
  simp only [ends, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hb
  rcases hb with ((rfl | rfl) | hb) | hb
  · refine .inl ⟨rfl, ?_⟩
    rw [Noise.Rate.fill_at, Noise.Rate.fill_at, low_at m₂, A₂, A_at, p₁, curveLow]
  · refine .inr (.inl ⟨rfl, ?_⟩)
    rw [Noise.Rate.fill_at, Noise.Rate.fill_at, high_at n₂, p₂, U₂, U_at, p₁, curveHigh]
  · split at hb
    · next le =>
      obtain rfl := List.mem_singleton.1 hb
      refine .inr (.inr (.inl ⟨rfl, le, ?_⟩))
      rw [Noise.Rate.fill_at, Noise.Rate.fill_at, inside_at n₂, p₂, U₂, V₂, U_at, V_at, p₁, curveInside]
    · cases hb
  · split at hb
    · next le =>
      obtain rfl := List.mem_singleton.1 hb
      refine .inr (.inr (.inr ⟨rfl, le, ?_⟩))
      rw [Noise.Rate.fill_at, Noise.Rate.fill_at, sure_at n₂, p₂, Q₂, ← p₁, Q_at n₁]
    · cases hb
end Ends

/-! ## The theorem -/

/-- **A memory with any number of rounds, its noise, its decoders and the numbers of its ends** -/
structure Every (n : ℕ) where
  name : String
  /-- `Memory(3, n)`, from the text for the number of rounds -/
  title : String → String
  memory : Memory n
  noise : Model
  data : Data
  resting : List ℕ
  laps : Laps
  /-- The decoder gets the checks from number `first` on, `more + 1` of them. -/
  first : ℕ
  more : ℕ
  /-- What an edge weighs -/
  weights : Weights
  /-- Check `i` of the graph is the check `first + order[i]` of the program. -/
  order : List ℕ
  ends : Ends
namespace Every
variable (M : Every n)
def stored : Stored n where
  name := M.name
  range := [[whole 0, .name "p", .div (whole M.ends.top.1) (whole M.ends.top.2)]]
  calls k := M.title (toString k)
  memory := M.memory
  noise := M.noise
  data := M.data
  resting := M.resting
  laps := M.laps
  first := M.first
  more := M.more
  ends := M.ends.ends
/-- **The graph for `k + 1` rounds**: its nodes are the bits of `d`, and its edges the errors that flip one or two of them. -/
def graph (k : ℕ) : DecoderProof.Graph := turnedEdges M.order (M.more + 1) (heavy M.weights M.ends.distance (k + 1)).graph
/-- `p` is the only name of the noise. -/
def terms : Terms := [("p", 1, 1, 1)]

/-- **What the kernel counts for the ends**: the ways from side to side with their weights, the errors after which every lightest set has another `L`, and one window -/
structure Counts (reach : Reach) (spare : ℕ) : Prop where
  odd : M.ends.distance % 2 = 1 ∧ 3 ≤ M.ends.distance ∧ 0 < M.ends.top.1 ∧ 0 < M.ends.top.2 ∧ 4 * M.ends.top.1 ≤ M.ends.top.2
  upper : Counted M.weights M.ends.distance reach (Curve reach.errors ((M.ends.distance + 1) / 2) (((reach.den : ℚ) / reach.num) ^ M.weights.top) ((M.ends.top.1 : ℚ) / M.ends.top.2)
    (M.ends.coefficients.map Short.value)) = true
  left : Counted M.weights M.ends.distance { reach with errors := (M.ends.distance + 1) / 2 - 1 + M.ends.leaving.length }
    (fun N _ _ => LerProof.Memory.Fewer M.weights M.ends.distance M.ends.short ((M.ends.distance + 1) / 2 - 1 + M.ends.leaving.length) (M.ends.leaving.map Short.value) N) = true
  sure : LerProof.Memory.Ways.Meets M.weights M.ends.distance (M.ends.distance - 1) spare M.ends.sets.1.value M.ends.sets.2.value = true
  lower : Windowed M.ends.distance M.ends.window (Least M.ends.distance M.ends.four M.ends.ten M.ends.first.value M.ends.second.value ((M.ends.top.1 : ℚ) / M.ends.top.2)) = true

/-- **What the kernel compares**: the circuit with its noise is the program with the noise of the model, and its parts are those of the memory in LerProof, with other names. -/
structure Links (qubits results : List ℕ) : Prop where
  fits : M.stored.Fits M.stored.found
  gets : M.stored.Gets M.stored.found
  runs : M.stored.Runs M.stored.found
  calm : M.stored.Calm M.stored.found
  turns : Turned M.order (M.more + 1)
  same : Matches M.laps terms M.ends.distance ((M.stored.found.reading M.first M.more).ordered M.order) qubits results
  can : M.laps.can terms 15 15 M.ends.top.1 M.ends.top.2 = true
  tick : M.laps.round.lines.contains (.line .tick) = true
  noise : ∀ k < 3, M.noise.fitsAll M.data M.resting (M.laps.circuit k) = true
  lets : M.noise.lets = []

variable {M}
theorem in_range {k : ℕ} {V : Values} (h : (M.stored.at_ k).InRange V) : 0 ≤ V.number "p" ∧ V.number "p" ≤ (M.ends.top.1 : ℝ) / M.ends.top.2 := by
  have := h _ (List.mem_singleton.2 rfl)
  simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq, Rate.at, Ends.whole_at] at this
  refine ⟨?_, this.2.1⟩
  have := this.1.1
  simpa using this

/-- **The theorem**: for every number of rounds `n = k + 1`, every `p` in the range, every state at the beginning, and every decoder that answers with a lightest set of edges. -/
theorem holds {reach : Reach} {spare : ℕ} {qubits results : List ℕ} (counts : M.Counts reach spare) (links : M.Links qubits results)
    (begins : M.memory.start.Meets M.memory.begins) (keeps : M.memory.round.Meets M.memory.keeps) (ends : M.memory.finish.Meets M.memory.ends) (fits : M.memory.fits = true) (k : ℕ) :
    (M.stored.at_ k).HoldsForLightest (M.graph k) := by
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
  have small : ∀ e ∈ (heavy M.weights d (k + 1)).graph, ∀ i ∈ e.D, i < N := fun e he i hi => by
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
  have low (a b : ℕ) (le : (a : ℝ) / b ≤ M.ends.top.1 / M.ends.top.2) : (a : ℚ) / b ≤ M.ends.top.1 / M.ends.top.2 := (Rat.cast_le (K := ℝ)).1 (by push_cast; exact le)
  have quarter (a b : ℕ) (hb : 0 < b) (le : (a : ℝ) / b ≤ M.ends.top.1 / M.ends.top.2) : 4 * a ≤ b := by
    refine LerProof.quarter hb (low a b le) ?_
    rw [← mul_div_assoc, div_le_one β₁]; exact_mod_cast small4
  let D' := fun s => D (turnBits M.order K N s)
  have hD' : LerProof.Memory.Lightest (heavy M.weights d (k + 1)).graph D' := lightest_turned turns small hD
  have both (a b : ℕ) (hb : 0 < b) (le : (a : ℝ) / b ≤ M.ends.top.1 / M.ends.top.2) := LerProof.memory_curve_both counts.upper counts.lower (k + 1) a b odd hd (Nat.le_add_left 1 k) hb
    (by have := quarter a b hb le; omega) (div_pos (by exact_mod_cast α₀) β₁) (low a b le) hD'
  have event : (S.told_ w k).holds D = (S.told_ w k).tells fun x y => otherBit y (D x) := by
    funext r v; simp only [Asked.holds, Asked.tells, Stored.at_other]
  show S.noise.Ends S.resting n [([], false)] (S.laps.given k) (Noise.unroll (S.laps.circuit k)) V [] ((S.told_ w k).holds D) b.1 (b.2.at V)
  rw [event]
  have range : 0 < 15 ∧ 0 < M.ends.top.2 ∧ 15 * M.ends.top.1 ≤ M.ends.top.2 * 15 := ⟨by omega, β₀, by omega⟩
  rcases M.ends.ends_at V (k + 1) b hb with ⟨sign, value⟩ | ⟨sign, value⟩ | ⟨sign, long, value⟩ | ⟨sign, long, value⟩
  · rw [sign, value]
    refine Stored.law_ordered h g r c turns links.same links.can range α₀ noise _ (curveLow_continuous _ _ _ _ _ _ (k + 1)) (s := .ge) (fun a b hb le => ?_) fitted names h0 h1
    refine le_trans (le_of_eq ?_) (Rat.cast_le (K := ℝ).2 (both a b hb le).1)
    rw [curveLow, LerProof.Memory.Ways.least]; push_cast; rfl
  · rw [sign, value]
    refine Stored.law_ordered h g r c turns links.same links.can range α₀ noise _ (curveHigh_continuous _ _ (k + 1)) (s := .le) (fun a b hb le => ?_) fitted names h0 h1
    refine le_trans (Rat.cast_le (K := ℝ).2 (both a b hb le).2) (le_of_eq ?_)
    rw [curveHigh]; push_cast; rw [poly_cast]; push_cast; rfl
  · rw [sign, value]
    refine Stored.law_ordered h g r c turns links.same links.can range α₀ noise _ (curveInside_continuous _ _ _ (k + 1)) (s := .le) (fun a b hb le => ?_) fitted names h0 h1
    refine le_trans (Rat.cast_le (K := ℝ).2 (LerProof.memory_curve_inside_lightest counts.upper counts.left (k + 1) a b odd hd (Nat.le_add_left 1 k) hb
      (by have := quarter a b hb le; omega) (div_pos (by exact_mod_cast α₀) β₁) (low a b le) hD')) (le_of_eq ?_)
    have long : M.ends.short ≤ k + 1 := long
    rw [curveInside, if_pos long]; push_cast; rw [poly_cast, poly_cast]; push_cast; rfl
  · rw [sign, value]
    refine Stored.law_ordered h g r c turns links.same links.can range α₀ noise _ (curveSure_continuous _ _ _ (k + 1)) (s := .ge) (fun a b hb le => ?_) fitted names h0 h1
    refine le_trans (le_of_eq ?_) (Rat.cast_le (K := ℝ).2 (LerProof.memory_meets_lightest counts.sure (k + 1) a b odd hd (by have := long; omega) hb (quarter a b hb le) hD'))
    rw [curveSure, calm]; push_cast; rfl
end Every
end LogicalQ
