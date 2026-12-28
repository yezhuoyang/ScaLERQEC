import LerProof.HalvesAbove
import LerProof.SoundLaw
/-!
# A union bound that counts a tie once

The union bound of `Union` charges a logical operator with `w` symptoms whenever `⌈w / 2⌉` of them have occurred.  For even
`w` this counts every way to choose half of the operator.  But if exactly half has occurred, the other half is an equally
good explanation, and a decoder that explains each syndrome with the fewest symptoms can be wrong on one of the two only.  So
only half of the ways count:

    LER ≤ Σ_w N_w · choose w (w/2 + 1) · q ^ (w/2 + 1)  +  Σ_{w even} N_w · choose (w - 1) (w/2 - 1) · q ^ (w/2)  +  T^k / k!

where `choose (w - 1) (w/2 - 1)` is half of `choose w (w/2)` (`choose_half`).  For odd `w` this is the bound of `Union`.

The proof needs more of the noise than a coupling: the symptoms must occur independently (`Product`).  Take the fewest
symptoms `ξ s` that the decoder may have in mind for each syndrome `s`.  If the decoder errs on `y`, some logical operator
`z` is a part of `ξ s + y`, and at most half of it is outside of `y`.  If exactly half of `z` has occurred, look at `y + z`:
it has the same syndrome, and `z` is no part of `ξ s + (y + z)`.  So of the two sets `y` and `y + z`, which differ in the
symptoms of `z` only, at most one is in the event "`z` is a part of `ξ s + y`, and exactly half of it has occurred".  Under
the product law each of the two has at most the probability `q ^ (w/2)` times the probability of what happens outside of `z`
(`tie_le`).

With faults that exclude each other (the three errors of `DEPOLARIZE1`), the symptoms are not independent, and the last step
fails: given the symptoms in `z`, what happens outside of `z` has another probability.
-/
namespace LerProof
open DecoderProof
namespace Halves
variable {E : (Choice → Rat) → Rat} {π : Nat → Rat}

/-- Set the marks of the list `F` to those of the pattern `c`. -/
def setTo (F : List Nat) (c y : Choice) : Choice := fun i => if F.contains i then c i else y i

private theorem picked_iff {F : List Nat} {i : Nat} : picked F i = true ↔ i ∈ F := List.contains_iff_mem

private theorem setTo_put {F : List Nat} {i : Nat} (hi : i ∈ F) (c y : Choice) (b : Bool) :
    setTo F c (put y i b) = setTo F c y := by
  funext j
  by_cases hj : j ∈ F
  · simp [setTo, hj]
  · have : j ≠ i := fun e => hj (e ▸ hi)
    simp [setTo, hj, put, this]

private theorem setTo_self {F : List Nat} {c y : Choice} (h : ∀ i ∈ F, y i = c i) : setTo F c y = y := by
  funext j
  by_cases hj : j ∈ F
  · simp [setTo, hj, h j hj]
  · simp [setTo, hj]

private theorem setTo_not (F : List Nat) (c y : Choice) :
    setTo F (fun i => !c i) y = fun i => setTo F c y i ^^ picked F i := by
  funext j
  by_cases hj : j ∈ F
  · simp [setTo, hj, picked]
  · simp [setTo, hj, picked]

/-- A pattern on a list has at most the probability `q ^ n` if it has `n` marks. -/
private theorem wgt_pattern_le (law : Product E π) {q : Rat} (h₀ : 0 ≤ q) (c : Choice) {L : List Nat}
    (hq : ∀ i ∈ L, π i ≤ q) :
    wgt (fun i => if c i then π i else 1 - π i) L ≤ q ^ (L.filter c).length := by
  have nonneg (i : Nat) : 0 ≤ (if c i then π i else 1 - π i) := by
    have := law.prob_nonneg i; have := law.prob_le_one i; split <;> grind
  induction L with
  | nil => rw [wgt, List.filter_nil, List.length_nil, Rat.pow_zero]; exact Rat.le_refl
  | cons i L ih =>
    have ih := ih fun j hj => hq j (List.mem_cons_of_mem i hj)
    have rest := wgt_nonneg nonneg L
    have hi := hq i (List.mem_cons_self ..)
    have p0 := law.prob_nonneg i
    have p1 := law.prob_le_one i
    rw [wgt]
    cases hc : c i
    · rw [List.filter_cons_of_neg (by simp [hc])]
      simp only [Bool.false_eq_true, if_false]
      have := Rat.mul_le_mul_of_nonneg_right (show 1 - π i ≤ 1 by grind) rest
      grind
    · rw [List.filter_cons_of_pos (by simp [hc]), List.length_cons, Rat.pow_succ]
      simp only [if_true]
      have a := Rat.mul_le_mul_of_nonneg_left ih p0
      have b := Rat.mul_le_mul_of_nonneg_right hi (Rat.pow_nonneg h₀ (n := (L.filter c).length))
      grind

private theorem length_filter_not (p : Nat → Bool) (L : List Nat) :
    (L.filter p).length + (L.filter fun i => !p i).length = L.length := by
  induction L with
  | nil => rfl
  | cons i L ih => cases h : p i <;> simp [h] <;> omega

private theorem length_filter_picked {a L : List Nat} (sub : a.Sublist L) (nodup : L.Nodup) :
    (L.filter (picked a)).length = a.length :=
  ((List.perm_ext_iff_of_nodup (nodup.sublist List.filter_sublist) (nodup.sublist sub)).2 fun i => by
    rw [List.mem_filter, picked_iff]; exact ⟨fun h => h.2, fun h => ⟨sub.subset h, h⟩⟩).length_eq

private theorem le_rsum {α : Type} {l : List α} {f : α → Rat} (h : ∀ a ∈ l, 0 ≤ f a) {a : α} (ha : a ∈ l) : f
    a ≤ rsum l f := by
  induction l with
  | nil => cases ha
  | cons b l ih =>
    rw [rsum_cons]
    have rest : 0 ≤ rsum l f := rsum_nonneg fun x hx => h x (List.mem_cons_of_mem b hx)
    have := h b (List.mem_cons_self ..)
    rcases List.mem_cons.1 ha with rfl | ha
    · grind
    · have := ih (fun x hx => h x (List.mem_cons_of_mem b hx)) ha
      grind

/-- All marks of a list occur with the product of their probabilities. -/
private theorem all_eq (law : Product E π) {P : List Nat} (nodup : P.Nodup) :
    E (fun y => ind (∀ i ∈ P, y i = true)) = wgt π P := by
  have := law.exactly nodup (fun _ => true) (G := fun _ => 1) fun _ _ _ _ => rfl
  simpa only [Rat.mul_one, law.one, if_true] using this

/-- What a part `a` of the list `F'` adds: the marks of `f₀ :: F'` that occurred are those of `f₀ :: a`, or the others. -/
private noncomputable def pairTerm (B : Choice → Prop) (f₀ : Nat) (F' a : List Nat) (y : Choice) : Rat :=
  ind (∀ i ∈ f₀ :: F', y i = picked (f₀ :: a) i) * ind (B (setTo (f₀ :: F') (picked (f₀ :: a)) y))
    + ind (∀ i ∈ f₀ :: F', y i = !picked (f₀ :: a) i) * ind (B (setTo (f₀ :: F') (fun i => !picked (f₀ :: a) i) y))

/-- **A tie counts once.**  Let `B` be an event that never holds both for `y` and for `y` with the marks of `F` exchanged.
Then `B` holds, with exactly half of the marks of `F`, with at most the probability `choose (2k - 1) (k - 1) * q ^ k`, where
`F` has `2 k` marks.  This is half of the number of ways to choose `k` of them. -/
theorem tie_le (law : Product E π) {q : Rat} (h₀ : 0 ≤ q) {F : List Nat} (nodup : F.Nodup) (hq : ∀ i ∈ F, π i ≤ q) {k : Nat}
    (len : F.length = 2 * k) {B : Choice → Prop} (anti : F ≠ [] → ∀ y, B y → ¬ B fun i => y i ^^ picked F i) :
    E (fun y => ind (B y ∧ (F.filter y).length = k)) ≤ (choose (F.length - 1) (k - 1) : Nat) * q ^ k := by
  cases F with
  | nil =>
    obtain rfl : k = 0 := by simp at len; omega
    have := law.mono (f := fun y => ind (B y ∧ (([] : List Nat).filter y).length = 0)) (g := fun _ =>
        1) fun y => ind_le_one _
    rw [law.one] at this
    simpa [choose, Rat.pow_zero, Rat.mul_one] using this
  | cons f₀ F' =>
    obtain ⟨out, nodup'⟩ := List.nodup_cons.1 nodup
    have anti := anti (by simp)
    have lenF : F'.length + 1 = 2 * k := by simpa using len
    have nonneg (a : List Nat) (y : Choice) : 0 ≤ pairTerm B f₀ F' a y :=
      Rat.add_nonneg (Rat.mul_nonneg (ind_nonneg _) (ind_nonneg _)) (Rat.mul_nonneg (ind_nonneg _) (ind_nonneg _))
    -- the marks that occurred are one of the patterns
    have cover (y : Choice) :
        ind (B y ∧ ((f₀ :: F').filter y).length = k) ≤ rsum (parts F' (k - 1)) fun a => pairTerm B f₀ F' a y := by
      by_cases hy : B y ∧ ((f₀ :: F').filter y).length = k
      · rw [ind_true hy]
        obtain ⟨hB, cnt⟩ := hy
        have both := length_filter_not y F'
        cases h0 : y f₀
        · have cnt' : (F'.filter y).length = k := by simpa [List.filter_cons, h0] using cnt
          have ha : (F'.filter fun i => !y i) ∈ parts F' (k - 1) := by
            have := filter_mem_parts (fun i => !y i) F'
            rwa [show (F'.filter fun i => !y i).length = k - 1 by omega] at this
          have pat : ∀ i ∈ f₀ :: F', y i = !picked (f₀ :: F'.filter fun i => !y i) i := by
            intro i hi
            rcases List.mem_cons.1 hi with rfl | hi
            · simp [picked, h0]
            · have ne : i ≠ f₀ := fun e => out (e ▸ hi)
              cases hyi : y i <;> simp [picked, ne, hi, hyi]
          refine Rat.le_trans ?_ (le_rsum (fun a _ => nonneg a y) ha)
          have first := Rat.mul_nonneg (ind_nonneg (∀ i ∈ f₀ :: F', y i = picked (f₀ :: F'.filter fun i => !y i) i))
            (ind_nonneg (B (setTo (f₀ :: F') (picked (f₀ :: F'.filter fun i => !y i)) y)))
          rw [pairTerm, setTo_self pat, ind_true pat, ind_true hB, Rat.mul_one]
          grind
        · have cnt' : (F'.filter y).length + 1 = k := by simpa [List.filter_cons, h0] using cnt
          have ha : F'.filter y ∈ parts F' (k - 1) := by
            have := filter_mem_parts y F'
            rwa [show (F'.filter y).length = k - 1 by omega] at this
          have pat : ∀ i ∈ f₀ :: F', y i = picked (f₀ :: F'.filter y) i := by
            intro i hi
            rcases List.mem_cons.1 hi with rfl | hi
            · simp [picked, h0]
            · have ne : i ≠ f₀ := fun e => out (e ▸ hi)
              cases hyi : y i <;> simp [picked, ne, hi, hyi]
          refine Rat.le_trans ?_ (le_rsum (fun a _ => nonneg a y) ha)
          have second := Rat.mul_nonneg (ind_nonneg (∀ i ∈ f₀ :: F', y i = !picked (f₀ :: F'.filter y) i))
            (ind_nonneg (B (setTo (f₀ :: F') (fun i => !picked (f₀ :: F'.filter y) i) y)))
          rw [pairTerm, setTo_self pat, ind_true pat, ind_true hB, Rat.mul_one]
          grind
      · rw [ind_false hy]; exact rsum_nonneg fun a _ => nonneg a y
    -- each pair of patterns has at most the probability `q ^ k`
    have one (a : List Nat) (ha : a ∈ parts F' (k - 1)) : E (pairTerm B f₀ F' a) ≤ q ^ k := by
      obtain ⟨sub, la⟩ := mem_parts ha
      have free (c : Choice) : ∀ i ∈ f₀ :: F', ∀ (y : Choice) (b : Bool),
          ind (B (setTo (f₀ :: F') c (put y i b))) = ind (B (setTo (f₀ :: F') c y)) := fun i hi y b => by
        rw [setTo_put hi]
      have n₁ : ((f₀ :: F').filter (picked (f₀ :: a))).length = k := by
        rw [length_filter_picked (List.Sublist.cons_cons f₀ sub) nodup, List.length_cons, la]; omega
      have n₂ : ((f₀ :: F').filter fun i => !picked (f₀ :: a) i).length = k := by
        have := length_filter_not (picked (f₀ :: a)) (f₀ :: F')
        rw [n₁, List.length_cons] at this; omega
      have w₁ := wgt_pattern_le law h₀ (picked (f₀ :: a)) hq
      have w₂ := wgt_pattern_le law h₀ (fun i => !picked (f₀ :: a) i) hq
      rw [n₁] at w₁
      rw [n₂] at w₂
      have e₁ := law.nonneg (f := fun y => ind (B (setTo (f₀ :: F') (picked (f₀ :: a)) y))) fun y => ind_nonneg _
      have e₂ := law.nonneg (f := fun y => ind (B (setTo (f₀ :: F') (fun i => !picked (f₀ :: a) i) y))) fun y => ind_nonneg _
      have sum : E (fun y => ind (B (setTo (f₀ :: F') (picked (f₀ :: a)) y)))
          + E (fun y => ind (B (setTo (f₀ :: F') (fun i => !picked (f₀ :: a) i) y))) ≤ 1 := by
        rw [← law.add, ← law.one]
        refine law.mono fun y => ?_
        by_cases hb : B (setTo (f₀ :: F') (picked (f₀ :: a)) y)
        · have := anti _ hb
          rw [← setTo_not] at this
          rw [ind_true hb, ind_false this, Rat.add_zero]; exact Rat.le_refl
        · rw [ind_false hb]
          have := ind_le_one (B (setTo (f₀ :: F') (fun i => !picked (f₀ :: a) i) y))
          grind
      have split : pairTerm B f₀ F' a = fun y =>
          ind (∀ i ∈ f₀ :: F', y i = picked (f₀ :: a) i) * ind (B (setTo (f₀ :: F') (picked (f₀ :: a)) y))
          + ind (∀ i ∈ f₀ :: F', y i = !picked (f₀ :: a) i) * ind (B (setTo (f₀ :: F') (fun i => !picked (f₀ :: a) i) y)) :=
        funext fun y => rfl
      rw [split, law.add, law.exactly nodup (picked (f₀ :: a)) (free _),
        law.exactly nodup (fun i => !picked (f₀ :: a) i) (free _)]
      have a₁ := Rat.mul_le_mul_of_nonneg_right w₁ e₁
      have a₂ := Rat.mul_le_mul_of_nonneg_right w₂ e₂
      have a₃ := Rat.mul_le_mul_of_nonneg_left sum (Rat.pow_nonneg h₀ (n := k))
      grind
    refine Rat.le_trans (law.mono cover) ?_
    rw [law.sum, show (f₀ :: F').length - 1 = F'.length by simp]
    exact rsum_le_const (Rat.pow_nonneg h₀) one (Nat.le_of_eq (length_parts F' (k - 1)))

/-- **The union bound that counts a tie once**: more than half of a logical operator, exactly half of one with an even
number of symptoms, or many symptoms. -/
def tiesBound (q T : Rat) (top : Nat) (N : Nat → Nat) : Rat :=
  rsum (List.range (top + 1)) (fun w => ((N w * choose w (w / 2 + 1) : Nat) : Rat) * q ^ (w / 2 + 1))
    + rsum (List.range (top + 1))
      (fun w => if w % 2 = 0 then ((N w * choose (w - 1) (w / 2 - 1) : Nat) : Rat) * q ^ (w / 2) else 0)
    + power T ((top + 2) / 2)

private theorem choose_self (n : Nat) : choose n n = 1 ∧ ∀ k, n < k → choose n k = 0 := by
  induction n with
  | zero => exact ⟨rfl, fun k hk => by cases k with | zero => omega | succ k => rfl⟩
  | succ n ih =>
    refine ⟨by rw [choose, ih.1, ih.2 (n + 1) (by omega)], fun k hk => ?_⟩
    cases k with
    | zero => omega
    | succ k => rw [choose, ih.2 k (by omega), ih.2 (k + 1) (by omega)]

private theorem choose_symm (n : Nat) : ∀ k, k ≤ n → choose n k = choose n (n - k) := by
  induction n with
  | zero => intro k hk; obtain rfl : k = 0 := by omega
            rfl
  | succ n ih =>
    intro k hk
    cases k with
    | zero => rw [Nat.sub_zero, (choose_self (n + 1)).1]; rfl
    | succ k =>
      by_cases last : k = n
      · subst last; rw [Nat.sub_self, (choose_self (k + 1)).1]; rfl
      · rw [choose, show n + 1 - (k + 1) = (n - k - 1) + 1 by omega, choose, ih k (by omega), ih (k + 1) (by omega),
          show n - (k + 1) = n - k - 1 by omega, show n - k - 1 + 1 = n - k by omega]
        omega

/-- The number in the bound is half of the number of ways to choose half of an even number of things. -/
theorem choose_half (k : Nat) : 2 * choose (2 * (k + 1) - 1) (k + 1 - 1) = choose (2 * (k + 1)) (k + 1) := by
  rw [show 2 * (k + 1) - 1 = 2 * k + 1 by omega, show k + 1 - 1 = k by omega, show 2 * (k + 1) =
      (2 * k + 1) + 1 by omega, choose,
    choose_symm (2 * k + 1) (k + 1) (by omega), show 2 * k + 1 - (k + 1) = k by omega]
  omega

section bound
variable {G : Graph}

private theorem syndrome_congr {x y : Choice} (e : ∀ i < G.length, x i = y i) : G.syndrome x = G.syndrome y := by
  rw [Graph.syndrome_eq, Graph.syndrome_eq]; exact pick_congr fun i hi => e i (by simpa using hi)

private theorem observables_congr {x y : Choice} (e : ∀ i < G.length, x i = y i) : G.observables x = G.observables y := by
  rw [Graph.observables_eq, Graph.observables_eq]; exact pick_congr fun i hi => e i (by simpa using hi)

/-- **The union bound that counts a tie once**, for independent symptoms.  All symptoms have the same weight, each occurs
with a probability of at most `q`, the sum of the probabilities is at most `T`, and there are at most `N w` logical operators
with `w` symptoms. -/
theorem fails_le_ties (law : Product E π) {c : Nat} (weight : ∀ g ∈ G, g.w = c) (pos : 0 < c) {q T : Rat} (h₀ : 0 ≤ q)
    (hq : ∀ i < G.length, π i ≤ q) (hT : rsum (List.range G.length) π ≤ T) {top : Nat} {N : Nat → Nat}
    (count : ∀ w ≤ top, G.AtMost w (N w)) {D : Nat → Nat} (hD : MinWeight G D) :
    E (fun y => ind (D (G.syndrome y) ≠ G.observables y)) ≤ tiesBound q T top N := by
  obtain ⟨𝓛, h𝓛⟩ := Classical.axiomOfChoice (r := fun w 𝓛 => w ≤ top → (𝓛 : List (List Nat)).length ≤ N w ∧
    (∀ F ∈ 𝓛, F.Nodup ∧ F.length = w) ∧ ∀ z, G.Logical z → G.size z = w → ∃ F ∈ 𝓛, z = picked F) fun w => by
      by_cases hw : w ≤ top
      · obtain ⟨𝓛, h⟩ := count w hw; exact ⟨𝓛, fun _ => h⟩
      · exact ⟨[], fun h => absurd h hw⟩
  -- what the decoder has in mind for each syndrome
  obtain ⟨ξ, hξ⟩ := Classical.axiomOfChoice (r := fun s (x : Choice) => (∃ x', G.syndrome x' = s) →
    G.Best s x ∧ G.observables x = D s) fun s => by
      by_cases hs : ∃ x', G.syndrome x' = s
      · obtain ⟨x, hx⟩ := hD s hs; exact ⟨x, fun _ => hx⟩
      · exact ⟨quiet, fun h => absurd h hs⟩
  let K := (top + 2) / 2
  let inside (w : Nat) := (𝓛 w).filter fun F => F.all fun i => decide (i < G.length)
  let ties (w : Nat) := if w % 2 = 0 then inside w else []
  let more := (List.range (top + 1)).flatMap fun w => (inside w).flatMap fun F => parts F (w / 2 + 1)
  let Tie (w : Nat) (F : List Nat) (y : Choice) : Prop :=
    (G.syndrome (picked F) = 0 ∧ ∀ i ∈ F, ξ (G.syndrome y) i ≠ y i) ∧ (F.filter y).length = w / 2
  let f₁ (y : Choice) : Rat := rsum more fun P => ind (∀ i ∈ P, y i = true)
  let f₂ (y : Choice) : Rat := rsum (List.range (top + 1)) fun w => rsum (ties w) fun F => ind (Tie w F y)
  let f₃ (y : Choice) : Rat := rsum (subsets G.length K) fun F => ind (∀ i ∈ F, y i = true)
  have mem {w : Nat} {F : List Nat} (h : F ∈ inside w) : F ∈ 𝓛 w ∧ ∀ i ∈ F, i < G.length := by
    simpa [inside] using h
  have n₁ (y : Choice) : 0 ≤ f₁ y := rsum_nonneg fun _ _ => ind_nonneg _
  have n₂ (y : Choice) : 0 ≤ f₂ y := rsum_nonneg fun _ _ => rsum_nonneg fun _ _ => ind_nonneg _
  have n₃ (y : Choice) : 0 ≤ f₃ y := rsum_nonneg fun _ _ => ind_nonneg _
  have cover (y : Choice) : ind (D (G.syndrome y) ≠ G.observables y) ≤ f₁ y + f₂ y + f₃ y := by
    by_cases err : D (G.syndrome y) ≠ G.observables y
    · rw [ind_true err]
      obtain ⟨hx, ho⟩ := hξ (G.syndrome y) ⟨y, rfl⟩
      obtain ⟨x, ex⟩ : ∃ x, x = ξ (G.syndrome y) := ⟨_, rfl⟩
      rw [← ex] at hx ho
      have cut (ds : List Nat) (hd : ds.length = G.length) :
          pick ds (fun i => decide (i < G.length) && (x i ^^ y i)) = pick ds x ^^^ pick ds y := by
        rw [← pick_xor]; exact pick_congr fun i hi => by simp [hd ▸ hi]
      obtain ⟨z, hz, part⟩ := Graph.exists_logical (G := G) (x := fun i => decide (i < G.length) && (x i ^^ y i))
        (fun i h => by simp at h; exact h.1)
        (by rw [Graph.syndrome_eq, cut _ (by simp), ← Graph.syndrome_eq, ← Graph.syndrome_eq, hx.1, Nat.xor_self])
        (by
          rw [Graph.observables_eq, cut _ (by simp), ← Graph.observables_eq, ← Graph.observables_eq, ho]
          exact fun h => err (by
            rw [← Nat.xor_zero (D _), ← Nat.xor_self (G.observables y), ← Nat.xor_assoc, h, Nat.zero_xor]))
      have other (i : Nat) (h : z i = true) : x i = !y i := by
        have := part i h
        cases hx : x i <;> cases hy : y i <;> simp_all
      have half := hx.exchange hz.closed
      rw [show (fun i => z i && x i) = fun i => z i && !y i from funext fun i => by cases h : z i <;> simp [other, h],
        show (fun i => z i && !x i) = fun i => z i && y i from funext fun i => by cases h : z i <;> simp [other, h]] at half
      have half := half_size weight pos half
      by_cases hw : G.size z ≤ top
      · obtain ⟨F, hF, e⟩ := (h𝓛 _ hw).2.2 z hz rfl
        obtain ⟨nodup, len⟩ := (h𝓛 _ hw).2.1 F hF
        have range : ∀ i ∈ F, i < G.length := fun i hi => hz.inside i (by rw [e]; exact picked_iff.2 hi)
        have hFi : F ∈ inside (G.size z) := by simpa [inside, hF] using range
        have both : (fun i => z i && y i) = picked (F.filter y) := funext fun i => by
          rw [e, Bool.eq_iff_iff]; simp [picked]
        rw [both] at half
        have half := Nat.le_trans half (tot_picked_le _ _)
        by_cases much : G.size z / 2 + 1 ≤ (F.filter y).length
        · obtain ⟨P, hP, all⟩ := exists_part much
          have hm : P ∈ more := List.mem_flatMap.2 ⟨G.size z, List.mem_range.2 (by omega), List.mem_flatMap.2 ⟨F, hFi, hP⟩⟩
          have := le_rsum (f := fun P => ind (∀ i ∈ P, y i = true)) (fun _ _ => ind_nonneg _) hm
          rw [ind_true all] at this
          have := n₂ y; have := n₃ y
          show 1 ≤ f₁ y + f₂ y + f₃ y
          grind
        · have tie : Tie (G.size z) F y := ⟨⟨e ▸ hz.closed, fun i hi => by
            rw [← ex, other i (by rw [e]; exact picked_iff.2 hi)]; cases y i <;> simp⟩, by omega⟩
          have hFt : F ∈ ties (G.size z) := by
            have : G.size z % 2 = 0 := by omega
            simpa [ties, this] using hFi
          have a := le_rsum (f := fun F => ind (Tie (G.size z) F y)) (fun _ _ => ind_nonneg _) hFt
          have b := le_rsum (f := fun w => rsum (ties w) fun F => ind (Tie w F y))
            (fun _ _ => rsum_nonneg fun _ _ => ind_nonneg _) (List.mem_range.2 (show G.size z < top + 1 by omega))
          rw [ind_true tie] at a
          have := n₁ y; have := n₃ y
          show 1 ≤ f₁ y + f₂ y + f₃ y
          grind
      · have many : ∃ F ∈ subsets G.length K, ∀ i ∈ F, y i = true := by
          rcases few_or_many G.length K y with ⟨j, hj, F', hF', e'⟩ | many
          · exfalso
            have le : G.size (fun i => z i && y i) ≤ tot G.length fun i => (y i).toNat :=
              tot_mono fun i _ => by show (z i && y i).toNat ≤ (y i).toNat; cases z i <;> cases y i <;> decide
            rw [tot_congr (g := fun i => (picked F' i).toNat) fun i hi => by rw [e' i hi]] at le
            have := tot_picked_le G.length F'
            have := (mem_subsets hF').2.1
            omega
          · exact many
        obtain ⟨F, hF, all⟩ := many
        have := le_rsum (f := fun F => ind (∀ i ∈ F, y i = true)) (fun _ _ => ind_nonneg _) hF
        rw [ind_true all] at this
        have := n₁ y; have := n₂ y
        show 1 ≤ f₁ y + f₂ y + f₃ y
        grind
    · rw [ind_false err]
      have := n₁ y; have := n₂ y; have := n₃ y
      grind
  have price0 := law.prob_nonneg
  -- more than half of an operator
  have b₁ : E f₁ ≤ rsum (List.range (top + 1)) fun w => ((N w * choose w (w / 2 + 1) : Nat) : Rat) * q ^ (w / 2 + 1) := by
    have : E f₁ ≤ rsum more (wgt π) := by
      rw [show E f₁ = rsum more fun P => E fun y => ind (∀ i ∈ P, y i = true) from law.sum more _]
      refine rsum_le fun P hP => ?_
      obtain ⟨w, hw, hP⟩ := List.mem_flatMap.1 hP
      obtain ⟨F, hF, hP⟩ := List.mem_flatMap.1 hP
      have := List.mem_range.1 hw
      rw [all_eq law (((h𝓛 w (by omega)).2.1 F (mem hF).1).1.sublist (mem_parts hP).1)]
      exact Rat.le_refl
    refine Rat.le_trans this ?_
    rw [rsum_flatMap]
    refine rsum_le fun w hw => ?_
    obtain ⟨len, ok, _⟩ := h𝓛 w (by have := List.mem_range.1 hw; omega)
    exact halves_le price0 h₀ (Nat.le_trans (List.length_filter_le _ _) len) fun F hF =>
      ⟨(ok F (mem hF).1).2, fun i hi => hq i ((mem hF).2 i hi)⟩
  -- exactly half of an operator
  have b₂ : E f₂ ≤ rsum (List.range (top + 1))
      fun w => if w % 2 = 0 then ((N w * choose (w - 1) (w / 2 - 1) : Nat) : Rat) * q ^ (w / 2) else 0 := by
    rw [show E f₂ = rsum (List.range (top + 1)) fun w => E fun y => rsum (ties w) fun F => ind (Tie w F y) from law.sum _ _]
    refine rsum_le fun w hw => ?_
    have := List.mem_range.1 hw
    obtain ⟨len, ok, _⟩ := h𝓛 w (by omega)
    rw [law.sum]
    by_cases even : w % 2 = 0
    · rw [if_pos even, Rat.natCast_mul, Rat.mul_assoc]
      refine rsum_le_const (Rat.mul_nonneg Rat.natCast_nonneg (Rat.pow_nonneg h₀)) (fun F hF => ?_)
        (Nat.le_trans (by simp only [ties, if_pos even]; exact List.length_filter_le _ _) len)
      have hF : F ∈ inside w := by simpa only [ties, if_pos even] using hF
      obtain ⟨nodup, lenF⟩ := ok F (mem hF).1
      have := tie_le law h₀ nodup (fun i hi => hq i ((mem hF).2 i hi)) (k := w / 2) (by omega)
        (B := fun y => G.syndrome (picked F) = 0 ∧ ∀ i ∈ F, ξ (G.syndrome y) i ≠ y i) fun some y hy hy' => by
          obtain ⟨i, hi⟩ := List.exists_mem_of_ne_nil F some
          have same : G.syndrome (fun i => y i ^^ picked F i) = G.syndrome y := by
            rw [Graph.syndrome_xor, hy.1, Nat.xor_zero]
          have a := hy.2 i hi
          have b : ξ (G.syndrome fun i => y i ^^ picked F i) i ≠ (y i ^^ picked F i) := hy'.2 i hi
          rw [same, picked_iff.2 hi] at b
          revert a b
          cases ξ (G.syndrome y) i <;> cases y i <;> simp
      rwa [lenF] at this
    · rw [if_neg even, show ties w = [] by simp only [ties, if_neg even], rsum_nil]
      exact Rat.le_refl
  -- many symptoms
  have b₃ : E f₃ ≤ power T K := by
    rw [show E f₃ = rsum (subsets G.length K) fun F => E fun y => ind (∀ i ∈ F, y i = true) from law.sum _ _]
    have : rsum (subsets G.length K) (fun F => E fun y => ind (∀ i ∈ F, y i = true)) = rsum (subsets G.length K) (wgt π) :=
      rsum_congr fun F hF => all_eq law (mem_subsets hF).1
    rw [this]
    exact Rat.le_trans (subsets_le price0 G.length K) (power_mono (rsum_nonneg fun i _ => price0 i) hT K)
  have := law.mono cover
  rw [law.add, law.add] at this
  unfold tiesBound
  grind

/-- **The same for a circuit** whose symptoms are independent. -/
theorem ler_le_ties {C : Circuit} {dets obs : List Nat} (law : Independent C dets obs π)
    (same : dets = G.map (·.dets) ∧ obs = G.map (·.obs)) {c : Nat} (weight : ∀ g ∈ G, g.w = c) (pos : 0 < c) {q T : Rat}
    (h₀ : 0 ≤ q) (hq : ∀ i < G.length, π i ≤ q) (hT : rsum (List.range G.length) π ≤ T) {top : Nat} {N : Nat → Nat}
    (count : ∀ w ≤ top, G.AtMost w (N w)) {D : Nat → Nat} (hD : MinWeight G D) : C.ler D ≤ tiesBound q T top N := by
  obtain ⟨E, product, eq⟩ := law.ler_eq
  rw [eq D, same.1, same.2]
  simp only [← Graph.syndrome_eq, ← Graph.observables_eq]
  exact fails_le_ties product weight pos h₀ hq hT count hD

end bound

end Halves
end LerProof
