import LogicalQ.RepeatOne
/-!
# The lines of a derivation about a repeated round

    { q : Color(5), any state of the code } q, s[r] ← ShorRound(q) for r = 0, 1, … with errors T { s[r] ⊕ s[r − 1] = ∂T[r] }
    𝔼[ rounds ] ≤ 5 − E₁ + 2·E₁² − 3·E₂
    E₁ = P₀·(N₀ + N₁·(p/15) + …)
    E₁ ≤ …  for p = 1/10
    E₁ ≥ a₁,  E₁ ≤ b₁
    𝔼[ rounds ] ≤ 5 − a₁ + 2·b₁² − 3·a₂

The first line is a check of the kernel, for all errors of some calls without a decision.  The second one is about the rule of the loop.  Then each `Eₖ` has two ends for every p, and the last line puts them in.
`RepeatCalls.Once.holds` makes the assertion of the last line, `Runs.at_point` gives the numbers for one value of p, and `RepeatCalls.Once.says` the theorem about them.
-/
namespace LogicalQ
open Noise Noise.Spectrum Noise.Curves Noise.RoundMeans

/-- **What Lean computes once** about a turn: the call beside its noise, what is known at the beginning, the measurements behind each result, and what the errors of one round flip: first in the comparison with the round before,
then in that of the next round.  The shares are parts of `x/L`, for `x ≤ 1/P`, and the errors of one place have at most the probability `x` together. -/
structure RoundFound where
  turn : Straight
  start : SignSums
  reads : ℕ × List (List ℕ)
  shares : Shares
  x : String
  L : ℕ
  P : ℕ
/-- How many bits a comparison has -/
abbrev RoundFound.D (o : RoundFound) : ℕ := o.reads.2.length

/-- A line of the derivation -/
inductive RepeatFact
  /-- What the errors of some calls flip -/
  | flow
  /-- `𝔼[ rounds ] ≤ 5 − E₁ + 2·E₁² − 3·E₂` -/
  | words (s : Sign) (q : Runs)
  /-- A line about one of the `Eₖ`, which has a table of its own -/
  | run (k : Bool × ℕ) (c : Curved) (f : CurveFact)
  /-- `E₁ ≤ 0.0000043  for p = 1` -/
  | one (k : Bool × ℕ) (x : String) (q : ℕ × ℕ)
  /-- the mean -/
  | mean (ends : List (Sign × Rate))

namespace RepeatCalls
variable {m : ℕ} (e : RepeatCalls m)

/-- The mean of the counter -/
noncomputable def mean (o : RoundFound) (V : Values) (ψ : ScalerCore.Clifford.State) : ℝ :=
  (e.loop o.turn (o.start.at 0 []).length o.reads).rounds ⟨e.call.noise, List.range m, m, o.start.at 0 []⟩ V ψ

/-- **What a line means** -/
def fact (o : RoundFound) (V : Values) : RepeatFact → Prop
  | .flow => e.flows o.turn o.start o.reads o.shares o.x o.L o.L 1 o.P (e.most - 1) = true
  | .words s q => ∀ ψ, (o.start.at 0 []).Of m ψ → s.Holds (e.mean o V ψ) (q.value (RoundMeans.P o.D o.shares (V.number o.x / o.L)))
  | .run k c f => (c.shares = runTable o.D o.shares k ∧ c.x = o.x ∧ c.L = o.L) ∧ f.Holds e.call.one (runFound (o.D * k.2)) c V
  | .one k x q => x = o.x ∧ RoundMeans.P o.D o.shares (1 / o.L) k ≤ (q.1 / 10 ^ q.2 : ℚ)
  | .mean ends => ∀ ψ, (o.start.at 0 []).Of m ψ → ∀ b ∈ ends, b.1.Holds (e.mean o V ψ) ((e.whole b.2).at V)

/-- The text of a line -/
def line : RepeatFact → String
  | .flow => s!"\{ {comma (e.call.one.inputs.map Experiment.kind)}, any state of the code } {e.call.block}, {e.call.results}[r] ← {e.call.round}({e.call.block}) for r = 0, 1, … with errors T \{ {e.call.results}[r] ⊕ {e.call.results}[r − 1] = ∂T[r] }"
  | .words s q => s!"{e.call.asks} {Fact.sign s} {q.text}"
  | .run k c f => ((f.text e.call.one c).replace "ℙ[ ∂T = 0 ]" (runName k)).replace "P₀" (Rate.none c.x c.kinds).text
  | .one k x q => s!"{runName k} ≤ {(Rate.num q.1 q.2).text}  for {x} = 1"
  | .mean ends => Experiment.endsOf e.call.asks ends
/-- What the names stand for: `E₁ ≔ ℙ[ s[0] = s[1] ]` -/
def about (l : List (Bool × ℕ)) : List String :=
  "T ≔ the errors that happen" :: "∂T[r] ≔ the bits of s[r] ⊕ s[r − 1] that T flips, where s[−1] ≔ 0" ::
    l.map fun k => let s := e.call.results
      s!"{runName k} ≔ ℙ[ {" = ".intercalate ((List.range (if k.1 then k.2 else k.2 + 1)).map (s!"{s}[{·}]") ++ if k.1 then ["0"] else [])} ], if the calls just go on"

variable {e} {o : RoundFound} {V : Values} {s w t y v b N B Y : ℕ} {steps : List Spectrum.Step} {ms T : List ℕ} {k : Bool × ℕ} {c : Curved}

/-! ## The rules -/

/-- **H-words**: for each word of comparisons the counter is between these sums, and runs with a comparison between them are independent. -/
theorem H_words (flow : e.fact o V .flow) (enough : 1 < e.most) (fair : o.shares.fair o.D o.L 1 o.P = true) {few many : Parts} (within : e.rule.within (e.most - 1) few many = true)
    {q q' : Runs} (few_is : few.runs.sameAs q = true) (many_is : many.runs.sameAs q' = true) (fits : e.call.data.Fits V) (value : (e.call.noise.values V).number o.x = V.number o.x)
    (inside : 0 ≤ V.number o.x ∧ V.number o.x ≤ 1 / o.P) : e.fact o V (.words .ge q) ∧ e.fact o V (.words .le q') := by
  have both := fun ψ hψ => mean_words flow (by omega) (by omega) fair within few_is many_is fits value (by simpa using inside) (ψ := ψ) hψ
  exact ⟨fun ψ hψ => (both ψ hψ).1, fun ψ hψ => (both ψ hψ).2⟩

/-- **H-digits** for `Eₖ` -/
theorem H_digits_run {X : ℕ} (run : c.shares = runTable o.D o.shares k ∧ c.x = o.x ∧ c.L = o.L) (L₀ : Nat.blt 0 c.L = true) (places : matched c.shares steps ms = true)
    (counted : tally c.units ((seen c.shares).map (kindOf (c.units.map (·.1)))) = true) (small : smaller X c.units = true) (unit : X = c.L * c.P)
    (inside : fitsAll (o.D * k.2) X t steps 0 = true) (sizes : (Nat.beq N (Nat.add (halves steps) (Nat.mul b T.length)) && Nat.beq B (Nat.pow 2 b)) = true)
    (room : (Nat.blt 0 N && Nat.blt N v && roomyAll v N B steps 0) = true) (digits : LeadsB v N B steps 0 1 0 Y) (are : reads b (halves steps) c.units T Y = true) : e.fact o V (.run k c (.numbers T)) :=
  ⟨run, H_run_digits run.1 (Nat.blt_eq.mp L₀) places counted small unit inside sizes room digits are⟩
/-- **H-top** for `Eₖ` -/
theorem H_top_run {X : ℕ} (run : c.shares = runTable o.D o.shares k ∧ c.x = o.x ∧ c.L = o.L) (places : matched c.shares steps ms = true) (unit : X = c.L * c.P)
    (numbers : (Nat.blt (Nat.add s t) w && Nat.ble s t && Nat.blt 0 t && Nat.blt 0 X && fitsAll (o.D * k.2) X t steps 0) = true)
    (value : Leads w t steps 0 (2 ^ s) 0 y) {q : ℕ × ℕ} (le : Nat.ble (Nat.mul (Nat.add y (Nat.mul 2 steps.length)) (Nat.pow 10 q.2)) (Nat.mul q.1 (Nat.pow 2 s)) = true) :
    e.fact o V (.run k c (.top (.num q.1 q.2))) := ⟨run, H_run_top run.1 places unit numbers value le⟩
/-- **H-curve** for `Eₖ` -/
theorem H_curve_run {K : ℕ} {top : ℕ × ℕ} {low high : List (ℕ × ℕ)} (numbers : e.fact o V (.run k c (.numbers T))) (one : e.fact o V (.run k c (.top (.num top.1 top.2))))
    (closes : c.closes T K top low high = true) (inside : 0 ≤ V.number c.x ∧ V.number c.x ≤ 1 / c.P) :
    e.fact o V (.run k c (.often .ge (.curve c.x c.kinds low))) ∧ e.fact o V (.run k c (.often .le (.curve c.x c.kinds high))) :=
  have both := H_curve numbers.2 one.2 closes inside
  ⟨⟨numbers.1, both.1⟩, ⟨numbers.1, both.2⟩⟩
/-- Both ends of `Eₖ`, as the last line uses them -/
theorem between_run {low high : List (ℕ × ℕ)} (fine : (Nat.blt 0 c.L && kindsAre c.L c.kinds c.units && smaller (c.L * c.P) c.units) = true) (inside : 0 ≤ V.number c.x ∧ V.number c.x ≤ 1 / c.P)
    (ends : e.fact o V (.run k c (.often .ge (.curve c.x c.kinds low))) ∧ e.fact o V (.run k c (.often .le (.curve c.x c.kinds high)))) :
    0 ≤ (Rate.curve c.x c.kinds low).at V ∧ (Rate.curve c.x c.kinds low).at V ≤ RoundMeans.P o.D o.shares (V.number o.x / o.L) k ∧ RoundMeans.P o.D o.shares (V.number o.x / o.L) k ≤ (Rate.curve c.x c.kinds high).at V := by
  simp only [Bool.and_eq_true, Nat.blt_eq] at fine
  obtain ⟨⟨run, x, l⟩, h⟩ := ends.1
  rw [← x, ← l]
  exact run_between run fine.1.1 fine.1.2 fine.2 inside ⟨h, ends.2.2⟩

theorem run_nonneg (fair : o.shares.fair o.D o.L 1 o.P = true) (inside : 0 ≤ V.number o.x ∧ V.number o.x ≤ 1 / o.P) : 0 ≤ RoundMeans.P o.D o.shares (V.number o.x / o.L) k := by
  simp only [Noise.Shares.fair, Bool.and_eq_true, Nat.blt_eq, List.all_eq_true, Nat.ble_eq] at fair
  obtain ⟨⟨L₀, β₀⟩, fair⟩ := fair
  have L' : (0 : ℝ) < o.L := Nat.cast_pos.2 L₀
  have β' : (0 : ℝ) < o.P := Nat.cast_pos.2 β₀
  have x0 := inside.1
  rw [RoundMeans.P, RoundMeans.V]
  refine (G_const (0 : ℝ) _ _).symm.le.trans (G_mono (by positivity) (fun r hr => ?_) fun z _ => by split_ifs <;> simp)
  have h : (Curves.rate r : ℝ) * 1 ≤ o.L * o.P := by exact_mod_cast (fair r hr).2
  calc (Curves.rate r : ℝ) * (V.number o.x / o.L) ≤ Curves.rate r * (1 / o.P / o.L) := by gcongr; exact inside.2
    _ = Curves.rate r * 1 / (o.L * o.P) := by field_simp
    _ ≤ 1 := (div_le_one (by positivity)).2 h

/-- **One end is enough at `p = 1/P`**: each `Eₖ` is at least 0. -/
theorem top_run {q : ℕ × ℕ} (fair : o.shares.fair o.D o.L 1 o.P = true) (value : V.number o.x = 1 / c.P) (inside : V.number o.x ≤ 1 / o.P) (top : e.fact o V (.run k c (.top (.num q.1 q.2)))) :
    0 ≤ ((0 : ℚ) : ℝ) ∧ ((0 : ℚ) : ℝ) ≤ RoundMeans.P o.D o.shares (V.number o.x / o.L) k ∧ RoundMeans.P o.D o.shares (V.number o.x / o.L) k ≤ ((q.1 / 10 ^ q.2 : ℚ) : ℝ) := by
  obtain ⟨⟨run, -, l⟩, h⟩ := top
  refine ⟨by simp, Rat.cast_zero.le.trans (run_nonneg fair ⟨by rw [value]; positivity, inside⟩), ?_⟩
  have h : c.zeros (runFound (o.D * k.2)).asked.bits.length (1 / c.P) ≤ (q.1 : ℝ) / 10 ^ q.2 := h
  rw [show (runFound (o.D * k.2)).asked.bits.length = o.D * k.2 from List.length_replicate, ← run_zeros run, l] at h
  rw [value]; push_cast; exact h

/-- **H-one** for `Eₖ`, by the kernel: at `p = 1` it is at most what it is with less noise. -/
theorem H_one_run {L' : ℕ} {W' : Shares} {kinds : List OnePlace} (fits : kinds.all (·.fits o.L L') = true) (less : lessNoise kinds (runTable o.D o.shares k) = some W') (places : matched W' steps ms = true)
    (numbers : (Nat.blt (Nat.add s t) w && Nat.ble s t && Nat.blt 0 t && Nat.blt 0 L' && fitsAll (o.D * k.2) L' t steps 0) = true) (value : Leads w t steps 0 (2 ^ s) 0 y) {q : ℕ × ℕ}
    (le : Nat.ble (Nat.mul (Nat.add y (Nat.mul 2 steps.length)) (Nat.pow 10 q.2)) (Nat.mul q.1 (Nat.pow 2 s)) = true) : e.fact o V (.one k o.x q) := ⟨rfl, H_run_one fits less places numbers value le⟩
theorem one_run {x : String} {q : ℕ × ℕ} (fair : o.shares.fair o.D o.L 1 o.P = true) (value : V.number o.x = 1) (inside : V.number o.x ≤ 1 / o.P) (one : e.fact o V (.one k x q)) :
    0 ≤ ((0 : ℚ) : ℝ) ∧ ((0 : ℚ) : ℝ) ≤ RoundMeans.P o.D o.shares (V.number o.x / o.L) k ∧ RoundMeans.P o.D o.shares (V.number o.x / o.L) k ≤ ((q.1 / 10 ^ q.2 : ℚ) : ℝ) :=
  ⟨by simp, Rat.cast_zero.le.trans (run_nonneg fair ⟨by rw [value]; norm_num, inside⟩), by rw [value]; exact one.2⟩

/-- **From the ends of all `Eₖ` to those of the mean**: a positive multiple takes the end on its side, and a negative one the other end. -/
theorem H_least {q : Runs} (words : e.fact o V (.words .ge q)) {lo hi : Bool × ℕ → ℝ} {ks : List (Bool × ℕ)}
    (known : ∀ k ∈ ks, 0 ≤ lo k ∧ lo k ≤ RoundMeans.P o.D o.shares (V.number o.x / o.L) k ∧ RoundMeans.P o.D o.shares (V.number o.x / o.L) k ≤ hi k)
    (all : (q.all fun a => a.2.all fun k => ks.contains k) = true) {ψ : ScalerCore.Clifford.State} (hψ : (o.start.at 0 []).Of m ψ) : q.least lo hi ≤ e.mean o V ψ :=
  (Runs.least_le fun a ha k hk => known k (by simpa using List.all_eq_true.1 (List.all_eq_true.1 all a ha) k hk)).1.trans (words ψ hψ)
theorem H_most {q : Runs} (words : e.fact o V (.words .le q)) {lo hi : Bool × ℕ → ℝ} {ks : List (Bool × ℕ)}
    (known : ∀ k ∈ ks, 0 ≤ lo k ∧ lo k ≤ RoundMeans.P o.D o.shares (V.number o.x / o.L) k ∧ RoundMeans.P o.D o.shares (V.number o.x / o.L) k ≤ hi k)
    (all : (q.all fun a => a.2.all fun k => ks.contains k) = true) {ψ : ScalerCore.Clifford.State} (hψ : (o.start.at 0 []).Of m ψ) : e.mean o V ψ ≤ q.least hi lo :=
  (words ψ hψ).trans (Runs.least_le fun a ha k hk => known k (by simpa using List.all_eq_true.1 (List.all_eq_true.1 all a ha) k hk)).2

/-- **What the kernel has to check only once** for a program: the turn is a call that does what it promises, with this beginning and these results.  The values of p and the ends of a theorem do not matter for it. -/
structure Once (e : RepeatCalls m) (o : RoundFound) : Prop where
  right : e.call.right = true
  meets : e.call.body.Meets e.call.spec
  turns : e.call.turns = [o.turn]
  begins : e.call.one.start [] = some (o.start.at 0 [])
  gives : e.call.reads = some o.reads
/-- **From the last line to the assertion** -/
theorem Once.holds (h : e.Once o) (allows : ∀ V, e.call.InRange V → e.call.noise.InRange V) (some' : e.call.ends ≠ []) (last : ∀ V, e.call.InRange V → e.fact o V (.mean e.call.ends)) : e.Holds :=
  ⟨h.right, h.meets, allows, some', o.turn, _, o.reads, h.turns, h.begins, h.gives, last⟩

/-- The same program beside the same noise, with a name, values of p and ends of its own -/
def saying (e : RepeatCalls m) (name : String) (range : List (List Rate)) (ends : List (Sign × Rate)) : RepeatCalls m := ⟨{ e.call with name, range, ends }, [], e.rule, e.most⟩
/-- **From one program to another theorem about it** -/
theorem Once.says (h : e.Once o) {name : String} {range : List (List Rate)} {ends : List (Sign × Rate)} (allows : ∀ V, (e.saying name range ends).call.InRange V → e.call.noise.InRange V) (some' : ends ≠ [])
    (last : ∀ V, (e.saying name range ends).call.InRange V → ∀ ψ, (o.start.at 0 []).Of m ψ → ∀ b ∈ ends, b.1.Holds (e.mean o V ψ) (b.2.at V)) : (e.saying name range ends).Holds :=
  ⟨h.right, h.meets, allows, some', o.turn, _, o.reads, h.turns, h.begins, h.gives, last⟩
end RepeatCalls

/-! ## The ends, as they are written -/

namespace Runs
/-- Equal neighbours together, with their number -/
def together : List (Bool × ℕ) → List ((Bool × ℕ) × ℕ)
  | [] => []
  | k :: l => match together l with
    | [] => [(k, 1)]
    | x :: r => if x.1 = k then (k, x.2 + 1) :: r else (k, 1) :: x :: r
theorem together_prod (f : Bool × ℕ → ℝ) : ∀ l : List (Bool × ℕ), ((together l).map fun x => f x.1 ^ x.2).prod = (l.map f).prod
  | [] => rfl
  | k :: l => by
    have ih := together_prod f l
    rw [together, List.map_cons, List.prod_cons, ← ih]
    cases together l with
    | nil => simp
    | cons x r =>
      dsimp only
      split_ifs with h
      · simp only [List.map_cons, List.prod_cons, h, pow_succ]; ring
      · simp only [List.map_cons, List.prod_cons, pow_one]
/-- `2·b₁²` without its sign.  `f` writes the end of each `Eₖ`. -/
def term (f : Bool × ℕ → Rate) (a : ℤ × List (Bool × ℕ)) : Rate :=
  .product ((if a.1.natAbs = 1 ∧ a.2 ≠ [] then [] else [.num a.1.natAbs 0]) ++ (together a.2).map fun x => if x.2 = 1 then f x.1 else .pow (f x.1) (.num x.2 0))
def rateFrom (lo hi : Bool × ℕ → Rate) : Rate → Runs → Rate
  | r, [] => r
  | r, a :: q => rateFrom lo hi (if 0 ≤ a.1 then .add r (term lo a) else .sub r (term hi a)) q
/-- `5 − 2·b₁ + a₁² − b₂` -/
def rate (lo hi : Bool × ℕ → Rate) : Runs → Rate
  | [] => .num 0 0
  | a :: q => rateFrom lo hi (if 0 ≤ a.1 then term lo a else .neg (term hi a)) q

theorem term_at (V : Values) (f : Bool × ℕ → Rate) (a : ℤ × List (Bool × ℕ)) : (term f a).at V = |(a.1 : ℝ)| * (a.2.map fun k => (f k).at V).prod := by
  have number : (a.1.natAbs : ℝ) = |(a.1 : ℝ)| := by rw [Nat.cast_natAbs, Int.cast_abs]
  have parts : (((together a.2).map fun x => if x.2 = 1 then f x.1 else .pow (f x.1) (.num x.2 0)).map (·.at V)).prod = (a.2.map fun k => (f k).at V).prod := by
    rw [← together_prod, List.map_map]
    refine congrArg _ (List.map_congr_left fun x _ => ?_)
    simp only [Function.comp]
    split_ifs with h
    · rw [h, pow_one]
    · exact Rate.at_pow V _ _
  rw [term, Rate.product_at, List.map_append, List.prod_append, parts, ← number]
  split_ifs with h
  · rw [h.1]; simp
  · simp [Rate.at]
theorem rateFrom_at (V : Values) (lo hi : Bool × ℕ → Rate) : ∀ (q : Runs) (r : Rate), (rateFrom lo hi r q).at V = r.at V + q.least (fun k => (lo k).at V) fun k => (hi k).at V
  | [], r => by simp [rateFrom, least]
  | a :: q, r => by
    rw [rateFrom, rateFrom_at V lo hi q, least, least, List.map_cons, List.sum_cons, ← add_assoc]
    congr 1
    split_ifs with h
    · have h : (0 : ℝ) ≤ a.1 := by exact_mod_cast h
      show r.at V + (term lo a).at V = _
      rw [term_at, abs_of_nonneg h]
    · have h : (a.1 : ℝ) ≤ 0 := by exact_mod_cast (not_le.1 h).le
      show r.at V - (term hi a).at V = _
      rw [term_at, abs_of_nonpos h]; ring
/-- **What is written there is this end.** -/
theorem rate_at (V : Values) (lo hi : Bool × ℕ → Rate) (q : Runs) : (rate lo hi q).at V = q.least (fun k => (lo k).at V) fun k => (hi k).at V := by
  cases q with
  | nil => simp [rate, least, Rate.at]
  | cons a q =>
    rw [rate, rateFrom_at, least, least, List.map_cons, List.sum_cons]
    congr 1
    split_ifs with h
    · have h : (0 : ℝ) ≤ a.1 := by exact_mod_cast h
      rw [term_at, abs_of_nonneg h]
    · have h : (a.1 : ℝ) ≤ 0 := by exact_mod_cast (not_le.1 h).le
      show -(term hi a).at V = _
      rw [term_at, abs_of_nonpos h]; ring
end Runs
/-- `a₁` for the lower end of `E₁`, and `b₁` for the upper one: the letter, and the number of the run -/
def endName (letter : String) (k : Bool × ℕ) : Rate := .name (letter ++ ((runName k).drop 1).toString)
#guard (Runs.rate (endName "a") (endName "b") [(5, []), (-2, [(false, 1)]), (1, [(false, 1), (false, 1)]), (-1, [(true, 2)])]).text = "5 − 2·b₁ + a₁² − b′₂"

/-! ## One value of p -/

/-- The kinds of places of a run, and the numbers of both ends -/
structure RunEnds where
  kinds : List (ℕ × ℕ × ℕ)
  units : List (ℕ × ℕ)
  low : List (ℕ × ℕ)
  high : List (ℕ × ℕ)
/-- The ends at the fraction `r` -/
def RunEnds.lowAt (L : ℕ) (r : ℚ) (u : RunEnds) : ℚ := curveAt L u.units u.low r
def RunEnds.highAt (L : ℕ) (r : ℚ) (u : RunEnds) : ℚ := curveAt L u.units u.high r

theorem Runs.least_cast (lo hi : Bool × ℕ → ℚ) (q : Runs) : ((q.least lo hi : ℚ) : ℝ) = q.least (fun k => (lo k : ℝ)) fun k => (hi k : ℝ) := by
  unfold Runs.least
  rw [← eq_ratCast (Rat.castHom ℝ), map_list_sum, List.map_map]
  refine congrArg _ (List.map_congr_left fun a _ => ?_)
  simp only [Function.comp, map_mul, map_list_prod, List.map_map]
  split_ifs <;> simp [Function.comp_def]
/-- **At `p = r`** the ends of the `Eₖ` are fractions, and the kernel puts them in. -/
theorem Runs.at_point {x : String} {L : ℕ} (L₀ : Nat.blt 0 L = true) {table : Bool × ℕ → RunEnds} {V : Values} {r : ℚ} (value : V.number x = r) {q : Runs} (kinds : (q.all fun a => a.2.all fun k => kindsAre L (table k).kinds (table k).units) = true) :
    (q.least (fun k => (Rate.curve x (table k).kinds (table k).low).at V) fun k => (Rate.curve x (table k).kinds (table k).high).at V) = (q.least (fun k => (table k).lowAt L r) fun k => (table k).highAt L r : ℚ) ∧
      (q.least (fun k => (Rate.curve x (table k).kinds (table k).high).at V) fun k => (Rate.curve x (table k).kinds (table k).low).at V) = (q.least (fun k => (table k).highAt L r) fun k => (table k).lowAt L r : ℚ) := by
  have L₀ := Nat.blt_eq.mp L₀
  rw [Runs.least_cast, Runs.least_cast]
  have one (a) (ha : a ∈ q) (k) (hk : k ∈ a.2) (H : List (ℕ × ℕ)) : (Rate.curve x (table k).kinds H).at V = (curveAt L (table k).units H r : ℚ) := by
    rw [Rate.curve_at L₀ (List.all_eq_true.1 (List.all_eq_true.1 kinds a ha) k hk), curveAt_cast, value]
  constructor <;> refine congrArg List.sum (List.map_congr_left fun a ha => congrArg _ (congrArg List.prod (List.map_congr_left fun k hk => ?_))) <;> split_ifs <;> exact one a ha k hk _

/-- `p = a/b` -/
theorem Experiment.value_is {n : ℕ} {e : Experiment n} {x : String} {a b : ℕ} (range : e.range = [[.div (.num a 0) (.num b 0), .name x, .div (.num a 0) (.num b 0)]]) {V : Values} (h : e.InRange V) : V.number x = ((a / b : ℚ) : ℝ) := by
  have := h _ (range ▸ List.mem_singleton.2 rfl)
  simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq, Rate.at_div, Rate.at_num, Rate.at_name] at this
  rw [Rat.cast_div, Rat.cast_natCast, Rat.cast_natCast]
  exact le_antisymm this.2.1 this.1.1

theorem Experiment.value_one {n : ℕ} {e : Experiment n} {x : String} (range : e.range = [[.num 1 0, .name x, .num 1 0]]) {V : Values} (h : e.InRange V) : V.number x = 1 := by
  have := h _ (range ▸ List.mem_singleton.2 rfl)
  simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq, Rate.at_num, Rate.at_name] at this
  exact le_antisymm (by simpa using this.2.1) (by simpa using this.1.1)

/-- **The numbers at one value of p**: the best of these ends -/
def RepeatCalls.point (table : Bool × ℕ → RunEnds) (L P a b : ℕ) (lows highs : List Runs) (few many : ℕ × ℕ) : Bool :=
  Nat.ble (Nat.mul a P) b && Nat.blt 0 b && Nat.blt 0 L && Nat.blt 0 P && ((lows ++ highs).all fun q => q.all fun a => a.2.all fun k => kindsAre L (table k).kinds (table k).units) &&
    (lows.any fun q => decide ((few.1 : ℚ) / 10 ^ few.2 ≤ q.least (fun k => (table k).lowAt L (a / b)) fun k => (table k).highAt L (a / b))) &&
    highs.any fun q => decide (q.least (fun k => (table k).highAt L (a / b)) (fun k => (table k).lowAt L (a / b)) ≤ (many.1 : ℚ) / 10 ^ many.2)

theorem RepeatCalls.point_right {x : String} {table : Bool × ℕ → RunEnds} {L P a b : ℕ} {lows highs : List Runs} {few d many d' : ℕ} (h : point table L P a b lows highs (few, d) (many, d') = true) {V : Values}
    (value : V.number x = ((a / b : ℚ) : ℝ)) :
    (0 ≤ V.number x ∧ V.number x ≤ 1 / P) ∧ ∀ {mean : ℝ}, (∀ q ∈ lows, (q.least (fun k => (Rate.curve x (table k).kinds (table k).low).at V) fun k => (Rate.curve x (table k).kinds (table k).high).at V) ≤ mean) →
      (∀ q ∈ highs, mean ≤ q.least (fun k => (Rate.curve x (table k).kinds (table k).high).at V) fun k => (Rate.curve x (table k).kinds (table k).low).at V) →
      ∀ b ∈ [(Sign.ge, Rate.num few d), (Sign.le, Rate.num many d')], b.1.Holds mean (b.2.at V) := by
  simp only [point, Bool.and_eq_true, Nat.ble_eq, List.any_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨small, b₀⟩, L₀⟩, P₀⟩, kinds⟩, q, hq, low⟩, q', hq', high⟩ := h
  have b' : (0 : ℝ) < b := Nat.cast_pos.2 (Nat.blt_eq.mp b₀)
  have P' : (0 : ℝ) < P := Nat.cast_pos.2 (Nat.blt_eq.mp P₀)
  refine ⟨⟨by rw [value]; positivity, ?_⟩, fun {mean} ge le => ?_⟩
  · rw [value, Rat.cast_div, Rat.cast_natCast, Rat.cast_natCast, div_le_div_iff₀ b' P', one_mul]; exact_mod_cast (show a * P ≤ b from small)
  · have kinds := List.all_eq_true.1 kinds
    have low := (Rat.cast_le (K := ℝ)).2 low
    have high := (Rat.cast_le (K := ℝ)).2 high
    rw [← (Runs.at_point L₀ value (kinds q (List.mem_append_left _ hq))).1] at low
    rw [← (Runs.at_point L₀ value (kinds q' (List.mem_append_right _ hq'))).2] at high
    refine List.forall_mem_cons.2 ⟨le_trans ?_ (low.trans (ge q hq)), List.forall_mem_cons.2 ⟨((le q' hq').trans high).trans ?_, List.forall_mem_nil _⟩⟩ <;> simp [Rate.at]

/-- The same from the numbers `tops`, one for each `Eₖ` -/
def RepeatCalls.pointTop (tops : Bool × ℕ → ℚ) (lows highs : List Runs) (few many : ℕ × ℕ) : Bool :=
  (lows.any fun q => decide ((few.1 : ℚ) / 10 ^ few.2 ≤ q.least (fun _ => 0) tops)) && highs.any fun q => decide (q.least tops (fun _ => 0) ≤ (many.1 : ℚ) / 10 ^ many.2)
theorem RepeatCalls.pointTop_right {tops : Bool × ℕ → ℚ} {lows highs : List Runs} {few d many d' : ℕ} (h : pointTop tops lows highs (few, d) (many, d') = true) {V : Values} {mean : ℝ}
    (ge : ∀ q ∈ lows, q.least (fun _ => ((0 : ℚ) : ℝ)) (fun k => (tops k : ℝ)) ≤ mean) (le : ∀ q ∈ highs, mean ≤ q.least (fun k => (tops k : ℝ)) fun _ => ((0 : ℚ) : ℝ)) :
    ∀ b ∈ [(Sign.ge, Rate.num few d), (Sign.le, Rate.num many d')], b.1.Holds mean (b.2.at V) := by
  simp only [pointTop, Bool.and_eq_true, List.any_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨q, hq, low⟩, q', hq', high⟩ := h
  have low := (Rat.cast_le (K := ℝ)).2 low
  have high := (Rat.cast_le (K := ℝ)).2 high
  rw [Runs.least_cast] at low high
  refine List.forall_mem_cons.2 ⟨le_trans ?_ (low.trans (ge q hq)), List.forall_mem_cons.2 ⟨((le q' hq').trans high).trans ?_, List.forall_mem_nil _⟩⟩ <;> simp [Rate.at]
end LogicalQ
