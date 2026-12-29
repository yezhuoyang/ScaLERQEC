import LogicalQ.ToricRate
/-!
# The theorems about the toric code of every distance, as people read them

An `Assertion` has a formula in `d` and `p`.  Its text and its meaning come from the same data, and `#guard` compares the text.  The derivation is a list of lines: beside the text of each
line stands what it says in Lean, for every `d`, and `lower_lines` and `upper_lines` prove all of them.

* `toric_every`: the lower end, for every decoder, from the lines `lower`
* `toric_smallest`: the upper end, for every decoder of a smallest set, from the lines `upper`
-/
set_option linter.dupNamespace false
namespace LogicalQ.Torus
open Finset Layers.Far Noise ScalerCore.Clifford

/-! ## Assertions with a formula in `d` -/

/-- Which decoders? -/
inductive Who | every | smallest
def Who.Of (d : ℕ) (D : ℕ → Option ℕ) : Who → Prop
  | every => True
  | smallest => Smallest d D
def Who.text : Who → List String
  | every => ["c ← D(s), for every decoder D"]
  | smallest => ["c ← D(s), for every decoder D with", "  c = L(C), where C is a smallest set of errors with ∂C = s"]

/-- `t ≔ 6·√(p·(1 − p))` -/
def rateT : Rate := .mul (.num 6 0) (.sqrt (.mul (.name "p") (.sub (.num 1 0) (.name "p"))))
/-- The names in a formula: `d` is the distance, `F` is `most p d`, and `t` is `rateT` -/
noncomputable def numbers (d : ℕ) (V : Values) : Values := ((V.let_ "d" d).let_ "F" (most (V.number "p") d)).let_ "t" (rateT.at V)

/-- An assertion about the toric code, for every distance `d ≥ 2` -/
structure Assertion where
  name : String
  /-- the largest `p` -/
  largest : Rate
  sign : Sign
  bound : Rate
  whose : Who
  /-- what the names in the formula mean -/
  names : List String
/-- **What it means**: the statement about the final state, for every `d`, `p` and `D` as in the text -/
def Assertion.Holds (e : Assertion) : Prop := ∀ (d : ℕ) (V : Values), 2 ≤ d → 0 ≤ V.number "p" → V.number "p" ≤ e.largest.at V → ∀ D, e.whose.Of d D →
  Ends d V D e.sign (e.bound.at (numbers d V))
def Assertion.text (e : Assertion) : List String := [
  s!"theorem {e.name} (d : ℕ) (p : ℝ)",
  s!"d ≥ 2, 0 ≤ p ≤ {e.largest.text}",
  "{ q : Toric(d), ∀ i ∈ {0..1}, X̄[i](q) = 1 }",
  "{ ℙ[ ∃ i ∈ {0..1}, X̄[i](q) ≠ (−1)^c[i] ] " ++ (match e.sign with | .le => "≤" | .ge => "≥" | .eq => "=") ++ s!" {e.bound.text} }",
  "q, s ← ToricChecks(q)",
  s!"{OneLayer.model.name}(p)"] ++ e.whose.text ++ e.names

/-- `1 − ((1 + (1 − 2·F)^d)/2)²` -/
def lowerRate : Rate := .sub (.num 1 0) (.pow (.div (.add (.num 1 0) (.pow (.sub (.num 1 0) (.mul (.num 2 0) (.name "F"))) (.name "d"))) (.num 2 0)) (.num 2 0))
/-- `2·d/3·t^d/(1 − t)` -/
def upperRate : Rate := .div (.mul (.div (.mul (.num 2 0) (.name "d")) (.num 3 0)) (.pow (.name "t") (.name "d"))) (.sub (.num 1 0) (.name "t"))

/-- **The lower end** -/
def ToricEvery : Assertion := ⟨"ToricEvery", .div (.num 1 0) (.num 2 0), .ge, lowerRate, .every,
  ["F ≔ Σ_{2k > d} C(d, k)·p^k·(1 − p)^(d − k), and ½·C(d, d/2)·(p·(1 − p))^(d/2) more if d is even"]⟩
/-- **The upper end** -/
def ToricSmallest : Assertion := ⟨"ToricSmallest", .num 285 4, .le, upperRate, .smallest, [s!"t ≔ {rateT.text}"]⟩

/-- **`F`, as it is written there** -/
theorem F_is (p : ℝ) (d : ℕ) : most p d = ∑ k ∈ (range (d + 1)).filter (d < 2 * ·), (d.choose k * (p ^ k * (1 - p) ^ (d - k))) +
    if d % 2 = 0 then 1 / 2 * (d.choose (d / 2) * (p * (1 - p)) ^ (d / 2)) else 0 := by
  have split (k : ℕ) : overHalf d k * (d.choose k * (p ^ k * (1 - p) ^ (d - k))) = (if d < 2 * k then (d.choose k * (p ^ k * (1 - p) ^ (d - k)) : ℝ) else 0) +
      if k = d / 2 then (if d % 2 = 0 then 1 / 2 * (d.choose k * (p ^ k * (1 - p) ^ (d - k)) : ℝ) else 0) else 0 := by
    unfold overHalf
    by_cases a : d < 2 * k
    · rw [if_pos a, if_pos a, one_mul]; split_ifs with b c <;> first | (exfalso; omega) | ring
    · rw [if_neg a, if_neg a]
      by_cases b : d = 2 * k
      · rw [if_pos b, if_pos (by omega), if_pos (by omega)]; ring
      · rw [if_neg b]; split_ifs with c e <;> first | (exfalso; omega) | ring
  rw [most, sum_congr rfl fun k _ => split k, sum_add_distrib, ← Finset.sum_filter, sum_ite_eq' (range (d + 1)) (d / 2), if_pos (mem_range.2 (by omega))]
  congr 1
  split_ifs with h
  · rw [mul_pow, show d - d / 2 = d / 2 by omega]
  · rfl

/-! ## The derivations -/

/-- A line: its text, the rule, and what it says in Lean about the torus with the distance `m + 1` -/
structure Line where
  text : String
  rule : String
  means : (m : ℕ) → (1 : Fin (m + 1)) ≠ 0 → Values → Prop
/-- The lines with their numbers, and the rules in a column -/
def shown (l : List Line) : List String :=
  let wide := (l.map (·.text.length)).foldl max 0
  (l.zipIdx 1).map fun x => s!"{x.2}  {x.1.text}{"".pushn ' ' (wide - x.1.text.length + 3)}{x.1.rule}"
/-- **All lines are true**, for every distance `d ≥ 2` and the numbers `p` of the assertion. -/
def AllTrue (e : Assertion) (l : List Line) : Prop := ∀ (m : ℕ) (one : (1 : Fin (m + 1)) ≠ 0) (V : Values), 0 ≤ V.number "p" → V.number "p" ≤ e.largest.at V → ∀ x ∈ l, x.means m one V

open Classical in
/-- The sets of errors for which the decoder is not right -/
noncomputable def missed (m : ℕ) (D : ℕ → Option ℕ) : Finset (Finset (Edge m)) := univ.filter (Missed fun E => D (OneLayer.seen (S m) (back E)))
/-- `ℙ[T]` -/
noncomputable def ℙof {m : ℕ} (V : Values) (T : Finset (Edge m)) : ℝ := chance (fun _ : Edge m => V.number "p") univ T
open Classical in
/-- The loops that go around the torus, from an edge of X̄[0] or X̄[1] step by step back to it -/
noncomputable def loops {m : ℕ} (one : (1 : Fin (m + 1)) ≠ 0) : Finset (Finset (Edge m)) := univ.filter fun z => (between one).Closed z ∧ Lost line z ∧
  ∃ i, (∃ a, i ∈ line a) ∧ z ∈ (between one).ways (#z - 1) i ((between one).first i)

/-- `χᵢ(T) = (−1)^(c[i] ⊕ L(T)[i])`, where `c = D(∂T)` -/
noncomputable def χ (m : ℕ) (D : ℕ → Option ℕ) (i : Fin 2) (T : Finset (Edge m)) : ℝ :=
  if ((D (OneLayer.seen (S m) (back T))).any (·.testBit i) ^^ decide (#(T ∩ line i) % 2 = 1)) = true then -1 else 1

/-- What the letters mean -/
def letters : List String := ["T ≔ the qubits with an error.  ∂T ≔ the checks that they flip.  L(T) ≔ those of X̄[0], X̄[1] that they flip.  E ≔ c is not L(T)"]
/-- Line 1 of both derivations -/
def first : Line where
  text := "ℙ[E] = Σ_T p^|T|·(1 − p)^(2·d² − |T|), over all T with L(T) ≠ D(∂T)"
  rule := "by H-flow: s = ∂T, X̄[i](q) = (−1)^L(T)[i]"
  means m _ V := ∀ D, Ends (m + 1) V D .eq (∑ T ∈ missed m D, V.number "p" ^ #T * (1 - V.number "p") ^ (2 * (m + 1) ^ 2 - #T))

/-- **The derivation of the lower end** -/
def lower : List Line := [first, {
  text := "a ring z: d qubits around the torus, ∂z = 0, L(z) = (1, 0) or (0, 1), d rings each, all apart"
  rule := "by the code"
  means m _ _ := ∀ (a : Fin 2) (k : Fin (m + 1)), #(ring a k) = m + 1 ∧ (∀ c, #(ring a k ∩ star c) % 2 = 0) ∧ (∀ i, #(ring a k ∩ line i) % 2 = if a = i then 1 else 0) ∧
      ∀ b l, a ≠ b ∨ k ≠ l → Disjoint (ring a k) (ring b l) }, {
  text := "∂(T ⊕ z) = ∂T, so c is the same for T and for T ⊕ z, but L(T ⊕ z) = L(T) ⊕ L(z)"
  rule := "by line 2"
  means m _ _ := ∀ (D : ℕ → Option ℕ) (T : Finset (Edge m)) (a : Fin 2) (k : Fin (m + 1)),
    D (OneLayer.seen (S m) (back (symmDiff T (ring a k)))) = D (OneLayer.seen (S m) (back T)) ∧ ∀ i, #(symmDiff T (ring a k) ∩ line i) % 2 = (#(T ∩ line i) + if a = i then 1 else 0) % 2 }, {
  text := "𝔼[χ] ≤ (1 − 2·F)^k, if |χ(T)| ≤ 1 and χ(T ⊕ z) = −χ(T) for k rings z"
  rule := "by H-twins, ring by ring"
  means m _ V := ∀ (Z : List (Finset (Edge m))) (χ : Finset (Edge m) → ℝ), (∀ z ∈ Z, ∃ a k, z = ring a k) → Z.Pairwise Disjoint → (∀ T, |χ T| ≤ 1) → (∀ z ∈ Z, ∀ T, χ (symmDiff T z) = -χ T) →
    ∑ T, ℙof V T * χ T ≤ (1 - 2 * most (V.number "p") (m + 1)) ^ Z.length }, {
  text := "1 − ℙ[E] ≤ 𝔼[(1 + χ₀)/2·(1 + χ₁)/2] ≤ ((1 + (1 − 2·F)^d)/2)², χᵢ = (−1)^(c[i] ⊕ L(T)[i])"
  rule := "by line 4 for χ₀, χ₁ and χ₀·χ₁"
  means m _ V := ∀ D, 1 - ∑ T ∈ missed m D, ℙof V T ≤ ∑ T, ℙof V T * ((1 + χ m D 0 T) / 2 * ((1 + χ m D 1 T) / 2)) ∧
    ∑ T, ℙof V T * ((1 + χ m D 0 T) / 2 * ((1 + χ m D 1 T) / 2)) ≤ ((1 + (1 - 2 * most (V.number "p") (m + 1)) ^ (m + 1)) / 2) ^ 2 }]

/-- **The derivation of the upper end** -/
def upper : List Line := [first, {
  text := "{ s = ∂T } c ← D(s) { c = L(C) }, C a smallest set with ∂C = ∂T"
  rule := "by the promise of D"
  means m _ _ := ∀ D, Smallest (m + 1) D → ∀ T : Finset (Edge m), ∃ C : Finset (Edge m), (∀ c, #(C ∩ star c) % 2 = #(T ∩ star c) % 2) ∧
    (∀ U : Finset (Edge m), (∀ c, #(U ∩ star c) % 2 = #(T ∩ star c) % 2) → #C ≤ #U) ∧ ∃ c, D (OneLayer.seen (S m) (back T)) = some c ∧ ∀ i : Fin 2, decide (#(C ∩ line i) % 2 = 1) = c.testBit i }, {
  text := "L(C) ≠ L(T): then T has at least half of a loop z, with ∂z = 0 and L(z) ≠ 0"
  rule := "by line 2: C ⊕ z is not smaller than C"
  means m one _ := ∀ T C : Finset (Edge m), (∀ c, #(C ∩ star c) % 2 = #(T ∩ star c) % 2) → (∀ U : Finset (Edge m), (∀ c, #(U ∩ star c) % 2 = #(T ∩ star c) % 2) → #C ≤ #U) →
    (∃ i, #(C ∩ line i) % 2 ≠ #(T ∩ line i) % 2) → ∃ z ∈ loops one, #z ≤ 2 * #(T ∩ z) }, {
  text := "a loop has at least d qubits"
  rule := "by the distance of the code"
  means m one _ := ∀ z ∈ loops one, m + 1 ≤ #z }, {
  text := "at most 2·d·3^(l − 1) loops have l qubits"
  rule := "by counting: 2·d first qubits, 3 ways in each step"
  means m one _ := ∀ l, #((loops one).filter (#· = l)) ≤ 2 * (m + 1) * 3 ^ (l - 1) }, {
  text := "ℙ[T has at least half of z] ≤ (2·√(p·(1 − p)))^l for a loop z with l qubits"
  rule := "by H-sum over the parts of z"
  means m _ V := ∀ z : Finset (Edge m), ∑ T ∈ univ.filter (fun T => #z ≤ 2 * #(T ∩ z)), ℙof V T ≤ (2 * √(V.number "p" * (1 - V.number "p"))) ^ #z }, {
  text := "ℙ[E] ≤ Σ_{l ≥ d} 2·d·3^(l − 1)·(2·√(p·(1 − p)))^l = 2·d/3·t^d/(1 − t)"
  rule := "by H-union, lines 3 to 6"
  means m _ V := ∀ D, Smallest (m + 1) D → ∑ T ∈ missed m D, ℙof V T ≤ 2 * (m + 1) / 3 * (rateT.at V ^ (m + 1) / (1 - rateT.at V)) ∧
    HasSum (fun j : ℕ => 2 * (m + 1) * 3 ^ (m + 1 + j - 1) * (2 * √(V.number "p" * (1 - V.number "p"))) ^ (m + 1 + j)) (2 * (m + 1) / 3 * (rateT.at V ^ (m + 1) / (1 - rateT.at V))) }, {
  text := "t < 1 for these p: the upper end goes to 0 when d grows"
  rule := "by 36·p·(1 − p) < 1"
  means _ _ V := rateT.at V < 1 ∧ Filter.Tendsto (fun d => upperRate.at (numbers d V)) Filter.atTop (nhds 0) }]

theorem t_is (V : Values) : rateT.at V = 6 * √(V.number "p" * (1 - V.number "p")) := by simp [rateT, Rate.at]
theorem lower_is (d : ℕ) (V : Values) : lowerRate.at (numbers d V) = 1 - ((1 + (1 - 2 * most (V.number "p") d) ^ d) / 2) ^ 2 := by
  simp [lowerRate, numbers, Values.let_, Rate.at]
theorem upper_is (d : ℕ) (V : Values) : upperRate.at (numbers d V) = 2 * d / 3 * rateT.at V ^ d / (1 - rateT.at V) := by
  simp [upperRate, numbers, Values.let_, Rate.at]

/-! ## All lines are proved -/

theorem ℙof_is {m : ℕ} (V : Values) (T : Finset (Edge m)) : ℙof V T = V.number "p" ^ #T * (1 - V.number "p") ^ (2 * (m + 1) ^ 2 - #T) := by
  have all : #(univ : Finset (Edge m)) = 2 * (m + 1) ^ 2 := by simp [card_univ]; ring
  rw [ℙof, Layers.Far.chance, prod_const, prod_const, card_sdiff_of_subset (subset_univ _), all]
theorem first_line (m : ℕ) (one : (1 : Fin (m + 1)) ≠ 0) (V : Values) (h0 : 0 ≤ V.number "p") (h1 : V.number "p" ≤ 1) : first.means m one V := fun D => by
  refine ends_edges one D h0 h1 (s := .eq) ?_
  rw [missed]; exact sum_congr rfl fun T _ => ℙof_is V T
theorem all_one {m : ℕ} (V : Values) : ∑ T : Finset (Edge m), ℙof V T = 1 := by rw [← powerset_univ]; exact chance_all _ _

/-- Line 4 of the lower end -/
theorem twins {m : ℕ} (_ : (1 : Fin (m + 1)) ≠ 0) {V : Values} (h0 : 0 ≤ V.number "p") (h1 : V.number "p" ≤ 1 / 2) (Z : List (Finset (Edge m))) (χ : Finset (Edge m) → ℝ)
    (rings : ∀ z ∈ Z, ∃ a k, z = ring a k) (apart : Z.Pairwise Disjoint) (small : ∀ T, |χ T| ≤ 1) (turn : ∀ z ∈ Z, ∀ T, χ (symmDiff T z) = -χ T) :
    ∑ T, ℙof V T * χ T ≤ (1 - 2 * most (V.number "p") (m + 1)) ^ Z.length := by
  have := turns_le (r := fun _ : Edge m => V.number "p") h0 h1 (fun _ => h0) (fun _ => h1.trans (by norm_num)) Z univ χ apart (fun _ _ => subset_univ _) (fun _ _ _ _ => rfl) (fun T _ => small T) fun z hz T _ => turn z hz T
  rw [powerset_univ, List.map_congr_left (g := fun _ => 1 - 2 * most (V.number "p") (m + 1)) fun z hz => by obtain ⟨a, k, rfl⟩ := rings z hz; rw [ring_card]] at this
  simpa using this

/-- **Every line of the lower end** -/
theorem lower_lines : AllTrue ToricEvery lower := fun m one V h0 h1 => by
  classical
  have h1 : V.number "p" ≤ 1 / 2 := by simpa [ToricEvery, Rate.at] using h1
  have parity (T : Finset (Edge m)) (a k) (i) : #(symmDiff T (ring a k) ∩ line i) % 2 = (#(T ∩ line i) + if a = i then 1 else 0) % 2 := by
    rw [parity_symmDiff, Nat.add_mod, ring_line]; split_ifs <;> simp [Nat.add_mod]
  have same (D : ℕ → Option ℕ) (T : Finset (Edge m)) (a k) : D (OneLayer.seen (S m) (back (symmDiff T (ring a k)))) = D (OneLayer.seen (S m) (back T)) := by
    refine congrArg D ((seen_same one _ _).2 fun c => ?_)
    rw [edges_back, edges_back, parity_symmDiff]; have := ring_closed one a k c; change #(ring a k ∩ star c) % 2 = 0 at this; omega
  simp only [lower, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true]
  refine ⟨first_line m one V h0 (h1.trans (by norm_num)), fun a k => ⟨ring_card a k, ring_closed one a k, fun i => ring_line a i k, fun b l h => rings_apart h⟩, fun D T a k => ⟨same D T a k, parity T a k⟩, ?_, fun D => ?_⟩
  · exact twins one h0 h1
  · have pos (T : Finset (Edge m)) : 0 ≤ ℙof V T := chance_nonneg (fun _ => h0) (fun _ => h1.trans (by norm_num)) _ _
    have two (i) (T : Finset (Edge m)) : χ m D i T = 1 ∨ χ m D i T = -1 := by unfold χ; split_ifs <;> simp
    constructor
    · have total := all_one (m := m) V
      rw [← sum_filter_add_sum_filter_not univ (Missed fun E => D (OneLayer.seen (S m) (back E)))] at total
      rw [missed, sub_eq_of_eq_add' total.symm]
      refine (sum_le_sum fun T hT => ?_).trans (sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun T _ _ => mul_nonneg (pos T) ?_)
      · have right := (mem_filter.1 hT).2
        have one' (i) : χ m D i T = 1 := by
          unfold χ Missed at *
          cases answer : D (OneLayer.seen (S m) (back T)) with
          | none => simp [answer] at right
          | some c =>
            simp only [answer, not_exists, not_not] at right
            simp [right i]
        rw [one' 0, one' 1]; norm_num
      · rcases two 0 T with a | a <;> rcases two 1 T with b | b <;> rw [a, b] <;> norm_num
    · have turn (a k i) (T : Finset (Edge m)) : χ m D i (symmDiff T (ring a k)) = if a = i then -χ m D i T else χ m D i T := by
        have flip : decide (#(symmDiff T (ring a k) ∩ line i) % 2 = 1) = (decide (#(T ∩ line i) % 2 = 1) ^^ decide (a = i)) := by
          rw [parity]; rcases Nat.mod_two_eq_zero_or_one #(T ∩ line i) with e | e <;> by_cases h : a = i <;> simp [e, h, Nat.add_mod]
        rw [χ, χ, same D T a k, flip]
        by_cases h : a = i
        · simp only [h, decide_true, if_true]
          cases (D (OneLayer.seen (S m) (back T))).any (·.testBit i) <;> cases decide (#(T ∩ line i) % 2 = 1) <;> simp
        · simp [h]
      let Z (a : Fin 2) : List (Finset (Edge m)) := (List.finRange (m + 1)).map (ring a)
      have mem {a : Fin 2} {z} (h : z ∈ Z a) : ∃ l, z = ring a l := by obtain ⟨l, -, rfl⟩ := List.mem_map.1 h; exact ⟨l, rfl⟩
      have apart (a : Fin 2) : (Z a).Pairwise Disjoint := List.pairwise_map.2 ((List.nodup_finRange _).imp fun ne => rings_apart (.inr ne))
      have size (a : Fin 2) : (Z a).length = m + 1 := by simp [Z]
      have small (i) (T : Finset (Edge m)) : |χ m D i T| ≤ 1 := by rcases two i T with a | a <;> rw [a] <;> norm_num
      have mean (i) : ∑ T, ℙof V T * χ m D i T ≤ (1 - 2 * most (V.number "p") (m + 1)) ^ (m + 1) := by
        have := twins one h0 h1 (Z i) (χ m D i) (fun z hz => ⟨i, mem hz⟩) (apart i) (small i) fun z hz T => by obtain ⟨k, rfl⟩ := mem hz; rw [turn, if_pos rfl]
        rwa [size] at this
      have both : ∑ T, ℙof V T * (χ m D 0 T * χ m D 1 T) ≤ (1 - 2 * most (V.number "p") (m + 1)) ^ (m + 1 + (m + 1)) := by
        have := twins one h0 h1 (Z 0 ++ Z 1) (fun T => χ m D 0 T * χ m D 1 T)
          (fun z hz => by rcases List.mem_append.1 hz with h | h <;> obtain ⟨l, rfl⟩ := mem h <;> exact ⟨_, _, rfl⟩)
          (List.pairwise_append.2 ⟨apart 0, apart 1, fun z hz z' hz' => by obtain ⟨l, rfl⟩ := mem hz; obtain ⟨l', rfl⟩ := mem hz'; exact rings_apart (.inl (by decide))⟩)
          (fun T => by rw [abs_mul]; exact mul_le_one₀ (small 0 T) (abs_nonneg _) (small 1 T))
          fun z hz T => by rcases List.mem_append.1 hz with h | h <;> obtain ⟨l, rfl⟩ := mem h <;> simp only [turn] <;> norm_num
        rwa [List.length_append, size, size] at this
      have split : ∑ T, ℙof V T * ((1 + χ m D 0 T) / 2 * ((1 + χ m D 1 T) / 2)) =
          (∑ T : Finset (Edge m), ℙof V T + ∑ T, ℙof V T * χ m D 0 T + ∑ T, ℙof V T * χ m D 1 T + ∑ T, ℙof V T * (χ m D 0 T * χ m D 1 T)) / 4 := by
        rw [← sum_add_distrib, ← sum_add_distrib, ← sum_add_distrib, sum_div]; exact sum_congr rfl fun T _ => by ring
      rw [split, all_one]
      rw [pow_add] at both
      nlinarith [mean 0, mean 1]

/-- **Every line of the upper end** -/
theorem upper_lines : AllTrue ToricSmallest upper := fun m one V h0 h1 => by
  classical
  have h2 : V.number "p" ≤ 0.0285 := by simpa [ToricSmallest, Rate.at] using (h1.trans (le_of_eq (by norm_num [ToricSmallest, Rate.at])))
  have h1 : V.number "p" ≤ 1 / 2 := h2.trans (by norm_num)
  have small := below h2
  simp only [upper, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true]
  refine ⟨first_line m one V h0 (h1.trans (by norm_num)), fun D h T => on_edges one h T, fun T C same least lost => ?_, fun z hz => ?_, fun l => ?_, fun z => half_le h0 h1 (fun _ => rfl) z, fun D h => ?_, ?_, ?_⟩
  · obtain ⟨z, closed, lost, way, half⟩ := half_loop (G := between one) same least lost
    exact ⟨z, mem_filter.2 ⟨mem_univ _, closed, lost, way⟩, half⟩
  · obtain ⟨-, closed, lost, -⟩ := mem_filter.1 hz; exact far one closed lost
  · have sub : (loops one).filter (#· = l) ⊆ (both m).biUnion fun i => (between one).ways (l - 1) i ((between one).first i) := fun z hz => by
      obtain ⟨loop, size⟩ := mem_filter.1 hz
      obtain ⟨i, ⟨a, ha⟩, way⟩ := (mem_filter.1 loop).2.2.2
      exact mem_biUnion.2 ⟨i, line_both a ha, by rwa [size] at way⟩
    refine (card_le_card sub).trans (card_biUnion_le.trans ((sum_le_sum fun i _ => (between one).ways_card (l - 1) i _ ((between one).at_first i)).trans (le_of_eq ?_)))
    rw [sum_const, both_card, smul_eq_mul]
  · rw [t_is]
    set r := √(V.number "p" * (1 - V.number "p")) with hr
    have r0 : 0 ≤ r := Real.sqrt_nonneg _
    refine ⟨?_, ?_⟩
    swap
    · have := (hasSum_geometric_of_lt_one (r := 6 * r) (by positivity) small).mul_left (2 * ((m : ℝ) + 1) / 3 * (6 * r) ^ (m + 1))
      convert this using 1
      · funext j
        have e : (6 * r) ^ (m + 1) * (6 * r) ^ j = 3 ^ (m + 1 + j) * (2 * r) ^ (m + 1 + j) := by rw [← pow_add, ← mul_pow]; congr 1; ring
        rw [show m + 1 + j - 1 = m + j by omega, mul_assoc (2 * ((m : ℝ) + 1) / 3), e, show m + 1 + j = m + j + 1 by ring, pow_succ 3]; ring
      · ring
    refine lost_smallest one h0 h1 small fun E hE => ?_
    obtain ⟨C, same, least, c, answer, is⟩ := on_edges one h E
    rw [missed] at hE
    have no := (mem_filter.1 hE).2
    simp only [Missed, answer] at no
    obtain ⟨k, ne⟩ := no
    exact ⟨C, same, least, k, fun e => ne (by rw [← is k, e])⟩
  · rw [t_is]; exact small
  · simp only [upper_is, t_is]; exact goes_to_zero (by positivity) small

/-! ## The two theorems, as people read them -/

/-- **`{ q : Toric(d), X̄[i](q) = 1 }  q, s ← ToricChecks(q) ∥ PhaseFlip(p) ; c ← D(s)  { ℙ[…] ≥ 1 − ((1 + (1 − 2·F)^d)/2)² }`**, for every distance and every decoder -/
theorem toric_every : ToricEvery.Holds := fun d V hd h0 h1 D _ => by
  show Ends d V D .ge (lowerRate.at (numbers d V))
  rw [lower_is]; exact every_decoder hd D h0 (by simpa [ToricEvery, Rate.at] using h1)
/-- **`{ q : Toric(d), X̄[i](q) = 1 }  q, s ← ToricChecks(q) ∥ PhaseFlip(p) ; c ← D(s)  { ℙ[…] ≤ 2·d/3·t^d/(1 − t) }`**, for every distance and every decoder of a smallest set -/
theorem toric_smallest : ToricSmallest.Holds := fun d V hd h0 h1 D h => by
  have h2 : V.number "p" ≤ 0.0285 := h1.trans (le_of_eq (by norm_num [ToricSmallest, Rate.at]))
  show Ends d V D .le (upperRate.at (numbers d V))
  rw [upper_is, t_is]; exact smallest_set hd h h0 (h2.trans (by norm_num)) (below h2)

/-! Lean prints them, and compares them with the text here. -/
#guard ToricEvery.text = [
  "theorem ToricEvery (d : ℕ) (p : ℝ)",
  "d ≥ 2, 0 ≤ p ≤ 1/2",
  "{ q : Toric(d), ∀ i ∈ {0..1}, X̄[i](q) = 1 }",
  "{ ℙ[ ∃ i ∈ {0..1}, X̄[i](q) ≠ (−1)^c[i] ] ≥ 1 − ((1 + (1 − 2·F)^d)/2)² }",
  "q, s ← ToricChecks(q)",
  "PhaseFlip(p)",
  "c ← D(s), for every decoder D",
  "F ≔ Σ_{2k > d} C(d, k)·p^k·(1 − p)^(d − k), and ½·C(d, d/2)·(p·(1 − p))^(d/2) more if d is even"]
#guard letters ++ shown lower = [
  "T ≔ the qubits with an error.  ∂T ≔ the checks that they flip.  L(T) ≔ those of X̄[0], X̄[1] that they flip.  E ≔ c is not L(T)",
  "1  ℙ[E] = Σ_T p^|T|·(1 − p)^(2·d² − |T|), over all T with L(T) ≠ D(∂T)                             by H-flow: s = ∂T, X̄[i](q) = (−1)^L(T)[i]",
  "2  a ring z: d qubits around the torus, ∂z = 0, L(z) = (1, 0) or (0, 1), d rings each, all apart   by the code",
  "3  ∂(T ⊕ z) = ∂T, so c is the same for T and for T ⊕ z, but L(T ⊕ z) = L(T) ⊕ L(z)                 by line 2",
  "4  𝔼[χ] ≤ (1 − 2·F)^k, if |χ(T)| ≤ 1 and χ(T ⊕ z) = −χ(T) for k rings z                            by H-twins, ring by ring",
  "5  1 − ℙ[E] ≤ 𝔼[(1 + χ₀)/2·(1 + χ₁)/2] ≤ ((1 + (1 − 2·F)^d)/2)², χᵢ = (−1)^(c[i] ⊕ L(T)[i])        by line 4 for χ₀, χ₁ and χ₀·χ₁"]
#guard ToricSmallest.text = [
  "theorem ToricSmallest (d : ℕ) (p : ℝ)",
  "d ≥ 2, 0 ≤ p ≤ 0.0285",
  "{ q : Toric(d), ∀ i ∈ {0..1}, X̄[i](q) = 1 }",
  "{ ℙ[ ∃ i ∈ {0..1}, X̄[i](q) ≠ (−1)^c[i] ] ≤ 2·d/3·t^d/(1 − t) }",
  "q, s ← ToricChecks(q)",
  "PhaseFlip(p)",
  "c ← D(s), for every decoder D with",
  "  c = L(C), where C is a smallest set of errors with ∂C = s",
  "t ≔ 6·√(p·(1 − p))"]
#guard letters ++ shown upper = [
  "T ≔ the qubits with an error.  ∂T ≔ the checks that they flip.  L(T) ≔ those of X̄[0], X̄[1] that they flip.  E ≔ c is not L(T)",
  "1  ℙ[E] = Σ_T p^|T|·(1 − p)^(2·d² − |T|), over all T with L(T) ≠ D(∂T)           by H-flow: s = ∂T, X̄[i](q) = (−1)^L(T)[i]",
  "2  { s = ∂T } c ← D(s) { c = L(C) }, C a smallest set with ∂C = ∂T               by the promise of D",
  "3  L(C) ≠ L(T): then T has at least half of a loop z, with ∂z = 0 and L(z) ≠ 0   by line 2: C ⊕ z is not smaller than C",
  "4  a loop has at least d qubits                                                  by the distance of the code",
  "5  at most 2·d·3^(l − 1) loops have l qubits                                     by counting: 2·d first qubits, 3 ways in each step",
  "6  ℙ[T has at least half of z] ≤ (2·√(p·(1 − p)))^l for a loop z with l qubits   by H-sum over the parts of z",
  "7  ℙ[E] ≤ Σ_{l ≥ d} 2·d·3^(l − 1)·(2·√(p·(1 − p)))^l = 2·d/3·t^d/(1 − t)         by H-union, lines 3 to 6",
  "8  t < 1 for these p: the upper end goes to 0 when d grows                       by 36·p·(1 − p) < 1"]

/-! The program for `d = 3`, as an example.  For every `d` it has `2·d²` lines like that, and `program_meets` is its specification. -/
#guard (Toric.rows 3).checking.circuit.lines ((List.range 18).map fun i => (i, s!"s[{i}]")) 0 = [
  "s[0] = MPP X0*X3*X9*X11", "s[1] = MPP X1*X4*X9*X10", "s[2] = MPP X2*X5*X10*X11", "s[3] = MPP X3*X6*X12*X14", "s[4] = MPP X4*X7*X12*X13", "s[5] = MPP X5*X8*X13*X14",
  "s[6] = MPP X0*X6*X15*X17", "s[7] = MPP X1*X7*X15*X16", "s[8] = MPP X2*X8*X16*X17", "s[9] = MPP Z0*Z1*Z9*Z15", "s[10] = MPP Z1*Z2*Z10*Z16", "s[11] = MPP Z0*Z2*Z11*Z17",
  "s[12] = MPP Z3*Z4*Z9*Z12", "s[13] = MPP Z4*Z5*Z10*Z13", "s[14] = MPP Z3*Z5*Z11*Z14", "s[15] = MPP Z6*Z7*Z12*Z15", "s[16] = MPP Z7*Z8*Z13*Z16", "s[17] = MPP Z6*Z8*Z14*Z17"]
end LogicalQ.Torus
