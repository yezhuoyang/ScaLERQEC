import LogicalQ.RepeatAny
import LogicalQ.RepeatLarge
/-!
# The lines of a derivation about a repeated round

    { q : Color(5), any state of the code } q, s[r] ← ShorRound(q) for r = 0, 1 with errors T { s[r] ⊕ s[r − 1] = ∂T[r] }
    { S[i](q) = ±1 } q, s[r] ← ShorRound(q) for r = 0, 1, 2 with errors T { s[r] ⊕ s[r − 1] = ∂T[r] for r ≥ 1 }
    𝔼[ rounds ] ≤ 5 − E₁ + 2·E₁² − 3·E₂
    E₁ = P₀·(N₀ + N₁·(p/15) + …)
    E₁ ≤ …  for p = 1/10
    E₁ ≥ a₁,  E₁ ≤ b₁
    𝔼[ rounds ] ≤ 5 − a₁ + 2·b₁² − 3·a₂

The first two lines are checks of the kernel, for all errors of some calls without a decision: from the beginning, and after any others.  The next one is about the rule of the loop.  Then each `Eₖ` has two ends for every p, and the last line
puts them in.
`RepeatCalls.Once.holds` makes the assertion of the last line, `Runs.at_point` gives the numbers for one value of p, and `RepeatCalls.Once.says` the theorem about them.
For large p the rule almost never ends the calls, and one line `E₁ ≤ 0.0014  for 1/100 ≤ p ≤ 99/100`, and another one up to p = 1, are enough for each rule.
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
  /-- What the errors of some calls flip: `(true, k)` is about the first `k` calls, and `(false, k)` about `k + 1` calls after any others. -/
  | calls (k : Bool × ℕ)
  /-- `𝔼[ rounds ] ≤ 5 − E₁ + 2·E₁² − 3·E₂` -/
  | words (s : Sign) (q : Runs)
  /-- A line about one of the `Eₖ`, which has a table of its own -/
  | run (k : Bool × ℕ) (c : Curved) (f : CurveFact)
  /-- `E₁ ≤ 0.0014  for 1/100 ≤ p ≤ 99/100` -/
  | large (k : Bool × ℕ) (x : String) (r u q : ℕ × ℕ)
  /-- the mean -/
  | mean (ends : List (Sign × Rate))

namespace RepeatCalls
variable {m : ℕ} (e : RepeatCalls m)

/-- The mean of the counter -/
noncomputable def mean (o : RoundFound) (V : Values) (ψ : ScalerCore.Clifford.State) : ℝ :=
  (e.loop o.turn (o.start.at 0 []).length o.reads).rounds ⟨e.call.noise, List.range m, m, o.start.at 0 []⟩ V ψ

/-- **What a line means** -/
def fact (o : RoundFound) (V : Values) : RepeatFact → Prop
  | .calls k => e.OneCall o.turn o.start o.reads ∧ e.Known o.turn o.start o.reads o.shares o.x o.L o.L 1 o.P k
  | .words s q => ∀ ψ, (o.start.at 0 []).Of m ψ → s.Holds (e.mean o V ψ) (q.value (RoundMeans.P o.D o.shares (V.number o.x / o.L)))
  | .run k c f => (c.shares = runTable o.D o.shares k ∧ c.x = o.x ∧ c.L = o.L) ∧ f.Holds e.call.one (runFound (o.D * k.2)) c V
  | .large k x r u q => x = o.x ∧ ∀ p : ℝ, (r.1 / r.2 : ℝ) ≤ p → p ≤ u.1 / u.2 → RoundMeans.P o.D o.shares (p / o.L) k ≤ (q.1 / 10 ^ q.2 : ℚ)
  | .mean ends => ∀ ψ, (o.start.at 0 []).Of m ψ → ∀ b ∈ ends, b.1.Holds (e.mean o V ψ) ((e.whole b.2).at V)

/-- `q, s[r] ← ShorRound(q) for r = 0, 1 with errors T` -/
def turns (k : ℕ) : String := s!"{e.call.block}, {e.call.results}[r] ← {e.call.round}({e.call.block}) for r = {comma ((List.range k).map toString)} with errors T"
/-- The text of a line -/
def line : RepeatFact → String
  | .calls (true, k) => s!"\{ {comma (e.call.one.inputs.map Experiment.kind)}, any state of the code } {e.turns k} \{ {e.call.results}[r] ⊕ {e.call.results}[r − 1] = ∂T[r] }"
  | .calls (false, k) => s!"\{ S[i]({e.call.block}) = ±1 } {e.turns (k + 1)} \{ {e.call.results}[r] ⊕ {e.call.results}[r − 1] = ∂T[r] for r ≥ 1 }"
  | .words s q => s!"{e.call.asks} {Fact.sign s} {q.text}"
  | .run k c f => ((f.text e.call.one c).replace "ℙ[ ∂T = 0 ]" (runName k)).replace "P₀" (Rate.none c.x c.kinds).text
  | .large k x r u q => s!"{runName k} ≤ {(Rate.num q.1 q.2).short}  for {r.1}/{r.2} ≤ {x} ≤ {u.1}{if u.2 = 1 then "" else s!"/{u.2}"}"
  | .mean ends => Experiment.endsOf e.call.asks ends
/-- What the names stand for: `E₁ ≔ ℙ[ s[0] = s[1] ]` -/
def about (l : List (Bool × ℕ)) : List String :=
  "T ≔ the errors that happen" :: "∂T[r] ≔ the bits of s[r] ⊕ s[r − 1] that T flips, where s[−1] ≔ 0" ::
    l.map fun k => let s := e.call.results
      s!"{runName k} ≔ ℙ[ {" = ".intercalate ((List.range (if k.1 then k.2 else k.2 + 1)).map (s!"{s}[{·}]") ++ if k.1 then ["0"] else [])} ], if the calls just go on"

variable {e} {o : RoundFound} {V : Values} {s w t y v b N B Y : ℕ} {steps : List Spectrum.Step} {ms T : List ℕ} {k : Bool × ℕ} {c : Curved}

/-! ## The rules -/

/-- **H-words**: for each word of comparisons the counter is between these sums, and runs with a comparison between them are independent.  So the kernel looks only at the calls of one run. -/
theorem H_words {M : ℕ} {k₀ : Bool × ℕ} {ks : List (Bool × ℕ)} (calls : ∀ k ∈ k₀ :: ks, e.fact o V (.calls k)) (limit : e.most = M + 1) (hM : 0 < M) {few many : Parts} (between : e.rule.Between M few many)
    (known : ((few ++ many).all fun a => (RoundMeans.runs true 0 a.2).all fun k => (k₀ :: ks).contains k) = true) {q q' : Runs} (few_is : few.runs.sameAs q = true) (many_is : many.runs.sameAs q' = true)
    (fits : e.call.data.Fits V) (value : (e.call.noise.values V).number o.x = V.number o.x) (inside : 0 ≤ V.number o.x ∧ V.number o.x ≤ 1 / o.P) :
    e.fact o V (.words .ge q) ∧ e.fact o V (.words .le q') := by
  have both := fun ψ hψ => mean_blocks (calls k₀ List.mem_cons_self).1 limit hM between (fun a ha k hk => (calls k (by simpa using List.all_eq_true.1 (List.all_eq_true.1 known a ha) k hk)).2) fits value
    (by simpa using inside) (ψ := ψ) hψ
  rw [Runs.value_same _ few_is, Runs.value_same _ many_is] at both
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

/-- **H-large** for `Eₖ`, by the kernel: for every p from `r` to `u` it is at most what it is with less noise. -/
theorem H_large_run {L' : ℕ} {W' : Shares} {r u : ℕ × ℕ} {kinds : List OnePlace} (fits : kinds.all (·.fits r u o.L L') = true) (less : lessNoise kinds (runTable o.D o.shares k) = some W') (places : matched W' steps ms = true)
    (numbers : (Nat.blt (Nat.add s t) w && Nat.ble s t && Nat.blt 0 t && Nat.blt 0 L' && fitsAll (o.D * k.2) L' t steps 0) = true) (value : Leads w t steps 0 (2 ^ s) 0 y) {q : ℕ × ℕ}
    (le : Nat.ble (Nat.mul (Nat.add y (Nat.mul 2 steps.length)) (Nat.pow 10 q.2)) (Nat.mul q.1 (Nat.pow 2 s)) = true) : e.fact o V (.large k o.x r u q) :=
  ⟨rfl, fun _ low high => H_run_large fits less places numbers value le low high⟩
/-- Two such ends together, up to p = 1 -/
theorem large_both {x : String} {r u r' q : ℕ × ℕ} (first : e.fact o V (.large k x r u q)) (last : e.fact o V (.large k x r' (1, 1) q)) (meet : decide ((r'.1 / r'.2 : ℚ) ≤ u.1 / u.2) = true) : e.fact o V (.large k x r (1, 1) q) := by
  have meet := (Rat.cast_le (K := ℝ)).2 (of_decide_eq_true meet)
  push_cast at meet
  exact ⟨first.1, fun p low high => (le_total p (u.1 / u.2)).elim (first.2 p low) fun h => last.2 p (meet.trans h) high⟩
/-- **One end is enough for large p**: each `Eₖ` is at least 0. -/
theorem large_run {x : String} {r q : ℕ × ℕ} (fair : o.shares.fair o.D o.L 1 o.P = true) (inside : 0 ≤ V.number o.x ∧ V.number o.x ≤ 1 / o.P) (large : e.fact o V (.large k x r (1, 1) q))
    (range : (r.1 / r.2 : ℝ) ≤ V.number o.x ∧ V.number o.x ≤ 1) :
    0 ≤ ((0 : ℚ) : ℝ) ∧ ((0 : ℚ) : ℝ) ≤ RoundMeans.P o.D o.shares (V.number o.x / o.L) k ∧ RoundMeans.P o.D o.shares (V.number o.x / o.L) k ≤ ((q.1 / 10 ^ q.2 : ℚ) : ℝ) :=
  ⟨by simp, Rat.cast_zero.le.trans (run_nonneg fair inside), large.2 _ range.1 (by simpa using range.2)⟩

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

/-- The same round beside the same noise, with a rule of its own -/
def ruled (e : RepeatCalls m) (name calls : String) (range : List (List Rate)) (ends : List (Sign × Rate)) (rule : Until) (most : ℕ) : RepeatCalls m := ⟨{ e.call with name, calls, range, ends }, [], rule, most⟩
/-- What Lean has computed once does not depend on the rule. -/
theorem Once.ruled (h : e.Once o) (name calls : String) (range : List (List Rate)) (ends : List (Sign × Rate)) (rule : Until) (most : ℕ) : (e.ruled name calls range ends rule most).Once o := ⟨h.right, h.meets, h.turns, h.begins, h.gives⟩
theorem calls_ruled {k : Bool × ℕ} (h : e.fact o V (.calls k)) (name calls : String) (range : List (List Rate)) (ends : List (Sign × Rate)) (rule : Until) (most : ℕ) : (e.ruled name calls range ends rule most).fact o V (.calls k) := by
  refine ⟨⟨h.1.possible, h.1.measures, h.1.own, h.1.one, h.1.known, h.1.keeps⟩, ?_⟩
  obtain ⟨first, k⟩ := k
  cases first with
  | true => exact (h.2 : e.flows _ _ _ _ _ _ _ _ _ k = true)
  | false => exact (⟨h.2.noise, h.2.still, h.2.errors⟩ : (e.ruled name calls range ends rule most).Block _ _ _ _ _ _ _ _ _ k)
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

/-- `a/b ≤ p ≤ 1` -/
theorem Experiment.value_large {n : ℕ} {e : Experiment n} {x : String} {a b : ℕ} (range : e.range = [[.div (.num a 0) (.num b 0), .name x, .num 1 0]]) {V : Values} (h : e.InRange V) : (a / b : ℝ) ≤ V.number x ∧ V.number x ≤ 1 := by
  have := h _ (range ▸ List.mem_singleton.2 rfl)
  simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq, Rate.at_div, Rate.at_num, Rate.at_name] at this
  exact ⟨by simpa using this.1.1, by simpa using this.2⟩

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

/-- The numbers from an upper end `tops` for each `Eₖ` -/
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

/-- **For large p almost every experiment goes on up to the limit**, and one line about `E₁` is enough for each rule that waits for equal results.  Some rules ask for the first result, too, and need a line about `E′₁`. -/
theorem RepeatCalls.Once.limit {m : ℕ} {e : RepeatCalls m} {o : RoundFound} (h : e.Once o) {r : ℕ × ℕ} {tops : Bool × ℕ → ℕ × ℕ} {ks : List (Bool × ℕ)} {few d many d' : ℕ} (plain : e.lets = [])
    (ends : e.call.ends = [(.ge, .num few d), (.le, .num many d')]) (range : e.call.range = [[.div (.num r.1 0) (.num r.2 0), .name o.x, .num 1 0]]) (all : o.P = 1) (fair : o.shares.fair o.D o.L 1 o.P = true)
    (allows : ∀ V, e.call.data.Fits V → 0 ≤ V.number o.x → V.number o.x ≤ 1 → e.call.noise.InRange V) {low high : Runs}
    (words : ∀ V, e.call.data.Fits V → 0 ≤ V.number o.x ∧ V.number o.x ≤ 1 / o.P → e.fact o V (.words .ge low) ∧ e.fact o V (.words .le high)) (large : ∀ V, ∀ k ∈ ks, e.fact o V (.large k o.x r (1, 1) (tops k)))
    (only : ([low, high].all fun q => q.all fun a => a.2.all fun k => ks.contains k) = true) (numbers : pointTop (fun k => ((tops k).1 / 10 ^ (tops k).2 : ℚ)) [low] [high] (few, d) (many, d') = true) : e.Holds := by
  have inside (V : Values) (hV : e.call.InRange V) : (0 ≤ V.number o.x ∧ V.number o.x ≤ 1 / o.P) ∧ (r.1 / r.2 : ℝ) ≤ V.number o.x ∧ V.number o.x ≤ 1 := by
    have := Experiment.value_large range hV.2
    exact ⟨⟨le_trans (by positivity) this.1, by rw [all, Nat.cast_one, div_one]; exact this.2⟩, this⟩
  refine h.holds (fun V hV => allows V hV.1 (inside V hV).1.1 (inside V hV).2.2) (by rw [ends]; exact List.cons_ne_nil _ _) fun V hV => ?_
  obtain ⟨small, here⟩ := inside V hV
  simp only [List.all_cons, List.all_nil, Bool.and_true, Bool.and_eq_true] at only
  have known := fun k hk => large_run fair small (large V k hk) here
  intro ψ hψ
  have number (n d : ℕ) : e.whole (.num n d) = .num n d := by rw [whole, plain]; rfl
  rw [ends]
  have both := pointTop_right (V := V) numbers (List.forall_mem_cons.2 ⟨H_least (words V hV.1 small).1 known only.1 hψ, List.forall_mem_nil _⟩) (List.forall_mem_cons.2 ⟨H_most (words V hV.1 small).2 known only.2 hψ, List.forall_mem_nil _⟩)
  refine List.forall_mem_cons.2 ⟨?_, List.forall_mem_cons.2 ⟨?_, List.forall_mem_nil _⟩⟩ <;> dsimp only <;> rw [number]
  · exact both _ List.mem_cons_self
  · exact both _ (List.mem_cons_of_mem _ List.mem_cons_self)
end LogicalQ
