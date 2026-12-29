import LogicalQ.Experiment
/-!
# One assertion for all small `p`

In the other files a decoder is one that finds a lightest set of edges, or one that is at most `δ` heavier, and the weights are for the same `p` as the noise.  Then an assertion is about one value of
`p`, because a decoder is a fixed program and its weights are for one `p′`.  Here both are free:

    0 ≤ p ≤ 1/200
    { a(p) ≤ ℙ[ c ≠ L ] ≤ b(p) }
    c ← D(d), for Blossom and every other decoder D with
      c = L(C), where ∂C = d, and C is at most 1/20 heavier than a lightest such set of edges
      an edge weighs ln((1 − P)/P), where P is its probability under Noise(p′), for one p′ with 0 < p′ ≤ 1/200

So a program that was made for `p′ = 1/1000` is one of these decoders for every `p`, and so is one with new weights for each `p`.

`Experiment.HoldsForRange` is the meaning of the whole assertion, `Experiment.textForRange` prints it, and `HoldsForRange.at` gives the assertion for one published `p`.
-/
namespace LogicalQ
open Noise ScalerCore.Clifford
variable {n : ℕ}

/-- A series in `x`: `c₀·x^k·(1 − x)^(n − k) + c₁·x^(k + 1)·(1 − x)^(n − k − 1) + …`, where a number `(a, d)` is `a/10^d`.  The term for `k` is about `k` errors at `n` places. -/
def Noise.Rate.series (x : String) (n : ℕ) (cs : List (ℕ × ℕ)) (k : ℕ) : Rate :=
  let term (c : ℕ × ℕ) (k : ℕ) : Rate := .mul (.mul (.num c.1 c.2) (.pow (.name x) (.num k 0))) (.pow (.sub (.num 1 0) (.name x)) (.num (n - k) 0))
  match cs with
  | [] => .num 0 0
  | c :: cs => (cs.zipIdx (k + 1)).foldl (fun s c => .add s (term c.1 c.2)) (term c k)

theorem Noise.Rate.series_at (V : Values) (x : String) (n : ℕ) (cs : List (ℕ × ℕ)) (k : ℕ) :
    (Rate.series x n cs k).at V = ((cs.zipIdx k).map fun c => (c.1.1 : ℝ) / 10 ^ c.1.2 * V.number x ^ c.2 * (1 - V.number x) ^ (n - c.2)).sum := by
  cases cs with
  | nil => simp [Rate.series, Rate.at]
  | cons c cs =>
    have term (c : ℕ × ℕ) (k : ℕ) : (Rate.mul (.mul (.num c.1 c.2) (.pow (.name x) (.num k 0))) (.pow (.sub (.num 1 0) (.name x)) (.num (n - k) 0))).at V =
        (c.1 : ℝ) / 10 ^ c.2 * V.number x ^ k * (1 - V.number x) ^ (n - k) := by
      simp only [Rate.at, pow_zero, div_one, Real.rpow_natCast, Nat.cast_one]
    have fold (l : List ((ℕ × ℕ) × ℕ)) (s : Rate) : (l.foldl (fun s c => .add s (.mul (.mul (.num c.1.1 c.1.2) (.pow (.name x) (.num c.2 0))) (.pow (.sub (.num 1 0) (.name x)) (.num (n - c.2) 0)))) s).at V =
        s.at V + (l.map fun c => (c.1.1 : ℝ) / 10 ^ c.1.2 * V.number x ^ c.2 * (1 - V.number x) ^ (n - c.2)).sum := by
      induction l generalizing s with
      | nil => simp
      | cons c l ih => rw [List.foldl_cons, ih, Rate.at, term, List.map_cons, List.sum_cons, add_assoc]
    rw [Rate.series, List.zipIdx_cons, List.map_cons, List.sum_cons]
    exact (fold _ _).trans (by rw [term])

namespace Experiment
variable (e : Experiment n) (like : List (List Rate))

/-- **Values `p′` that a decoder can be made for**: they are in the range `like`, and none of them is 0. -/
def MadeFor (V' : Values) : Prop := e.data.Fits V' ∧ (∀ r ∈ like, (r.map (·.at V')).Pairwise (· ≤ ·)) ∧ ∀ x ∈ e.numbers, 0 < V'.number x
/-- **The decoder answers `L(C)`, where `C` is at most `δ` heavier than a lightest set**, with the weights for one `p′`. -/
def CloseFor (w : Weighs) (δ : Rate) (T : List Fault) (D : ℕ) (decoder : ℕ → Option ℕ) : Prop := ∃ V', e.MadeFor like V' ∧ w.Near (e.noise.values V') T D (δ.at (e.noise.values V')) decoder

/-- **What the assertion means**: as `Experiment.Holds`, for all decoders that are made for one `p′` of the range `like`. -/
def HoldsForRange : Prop := e.Right ∧ ∃ given asked operators, e.same given = true ∧ e.asked = some (asked, operators) ∧ ∃ w δ, e.whose = .sets w ∧ w.takes = .near δ ∧
  ∀ V : Values, e.data.Fits V → e.InRange V → ∀ x : List Bool, x.length = e.bits.length → ∃ start, e.start x = some start ∧
    ∃ T, asked.table (n + e.apart.length) start given (Noise.unroll e.circuit) operators = some T ∧
      w.Whole T asked.bits.length ∧ e.CloseFor like w δ T asked.bits.length e.decoder.decoder ∧
      ∀ decoder, e.CloseFor like w δ T asked.bits.length decoder → ∀ b ∈ e.ends,
        e.noise.Ends e.resting (n + e.apart.length) start given (Noise.unroll e.circuit) V operators (asked.holds decoder) b.1 (b.2.at V)

/-! ## The text -/

/-- `p′ = 1/1000`, or `0 < p′ ≤ 1/200` -/
def likeText : String := comma (like.map fun r => match r.map (·.text) with
  | [a, x, b] => if a = b then s!"{x}′ = {a}" else s!"{a} {if a = "0" then "<" else "≤"} {x}′ ≤ {b}"
  | _ => "?")
/-- An end that is a number stands in the assertion, and another one has a name there. -/
def endNamed (name : String) : Rate → String × List String
  | .num a d => ((Rate.num a d).short, [])
  | q => (s!"{name}({comma e.numbers})", [s!"  {name}({comma e.numbers}) ≔ {q.text}"])
def endsForRange : List String := match e.ends with
  | [(.ge, a), (.le, b)] =>
    let a := e.endNamed "a" a; let b := e.endNamed "b" b
    ["{ " ++ s!"{a.1} ≤ {e.asks} ≤ {b.1}" ++ " }"] ++ a.2 ++ b.2
  | _ => ["?"]
/-- **The assertion that people read.** -/
def textForRange : List String := match e.whose with
  | .sets ⟨_, _, .near _⟩ => (e.text.take 3) ++ e.endsForRange ++ e.programs.dropLast ++
      [s!"  an edge weighs ln((1 − P)/P), where P is its probability under {e.noise.name}{Noise.given ((e.noise.parameters.flatMap (·.1)).map fun x => if e.numbers.contains x then x ++ "′" else x)}, for one {comma (e.numbers.map (· ++ "′"))} with {likeText like}"]
  | _ => ["?"]
/-- The lines of this text that change for a published `p`: its value, what begins, and both ends -/
def textAt : List String := ((e.textForRange like).drop 1).take 3

/-! ## One value of `p` -/

/-- The same assertion for a smaller range, with other ends -/
def within (name : String) (range : List (List Rate)) (ends : List (Sign × Rate)) : Experiment n := { e with name := name, range := range, ends := ends }

variable {e like}
theorem within_asked {name : String} {range : List (List Rate)} {ends : List (Sign × Rate)} : (e.within name range ends).asked = e.asked := by
  have parts (size k : ℕ) (l : List (Option Compared)) : (e.within name range ends).partsFrom size k l = e.partsFrom size k l := by
    induction l generalizing k with
    | nil => rfl
    | cons c l ih => unfold partsFrom; simp only [ih]; rfl
  unfold asked; simp only [parts]; rfl
/-- A smaller end below, and a larger one above -/
theorem _root_.LogicalQ.Noise.Model.Ends.weaken {M : Model} {resting : List ℕ} {n : ℕ} {start : Start} {given : List (List Op)} {circuit : List Noisy} {V : Values} {Ps : List Product}
    {φ : (ℕ → Bool) → List Bool → Prop} {s s' : Sign} {q q' : ℝ} (is : M.Ends resting n start given circuit V Ps φ s q) (h : ∀ a, s.Holds a q → s'.Holds a q') : M.Ends resting n start given circuit V Ps φ s' q' := by
  obtain ⟨c, hc, ht, is⟩ := is
  exact ⟨c, hc, ht, fun ψ hψ results => h _ (is ψ hψ results)⟩
/-- **From the curve to one value of `p`**: the decoders are the same. -/
theorem HoldsForRange.at (h : e.HoldsForRange like) {name : String} {range : List (List Rate)} {ends : List (Sign × Rate)} (allowed : (e.within name range ends).allowed = true)
    (inside : ∀ V, (e.within name range ends).InRange V → e.InRange V)
    (le : ∀ V, (e.within name range ends).InRange V → ∀ b ∈ ends, ∃ a ∈ e.ends, a.1 = .ge ∧ b.1 = .ge ∧ b.2.at V ≤ a.2.at V ∨ a.1 = .le ∧ b.1 = .le ∧ a.2.at V ≤ b.2.at V) :
    (e.within name range ends).HoldsForRange like := by
  obtain ⟨right, given, asked, operators, same, found, w, δ, whose, takes, all⟩ := h
  refine ⟨right, given, asked, operators, ?_, within_asked.trans found, w, δ, whose, takes, fun V fits inR x hx => ?_⟩
  · unfold Experiment.same at same ⊢
    simp only [Bool.and_eq_true] at same ⊢
    exact ⟨⟨⟨⟨same.1.1.1.1, allowed⟩, same.1.1.2⟩, same.1.2⟩, same.2⟩
  · obtain ⟨start, starts, T, table, whole, own, all⟩ := all V fits (inside V inR) x hx
    refine ⟨start, starts, T, table, whole, own, fun decoder close b hb => ?_⟩
    obtain ⟨a, ha, h⟩ := le V inR b hb
    have := all decoder close a ha
    rcases h with ⟨h1, h2, h3⟩ | ⟨h1, h2, h3⟩
    · rw [h1] at this; rw [h2]; exact this.weaken (s := .ge) (s' := .ge) fun _ h => le_trans h3 h
    · rw [h1] at this; rw [h2]; exact this.weaken (s := .le) (s' := .le) fun _ h => le_trans h h3
end Experiment
end LogicalQ
