import LerProof.Symptoms
import DecoderProof.Cuts
import LerProof.Eval
/-!
# Rules for proofs without a certificate

The certificates need a graph whose edges have at most two ends.  For other circuits a person or an AI agent bounds the
failures, with the symptoms as marks.  The rules below do the parts that all such proofs have in common.  They hold for every graph,
also if its edges have many detectors and several observables.

* **Half of a logical operator** (`MinWeight.half`).  A *logical operator* is a set of edges that flips no detector but some
  observable.  Whenever a decoder within the contract errs, there is an irreducible logical operator of which at least half has
  occurred, in terms of weight and up to the tolerance.
* **From symptoms to edges** (`Made`).  The noise of a circuit is given by symptoms, and the contract speaks about edges.  A
  table tells of which edges each symptom is made, and `Made.half` is the previous rule for circuits.
* **Few symptoms** (`few_or_many`).  Either fewer than `k` symptoms have occurred, and then they are one of the sets that
  `subsets` lists, or some `k` of them have occurred.  `Symptoms.many` bounds the probability of the second case.
* **Whole numbers** (`rsum_wgt`, `force`).  The sum in a union bound is a whole number over a power of the denominator, and
  the kernel computes with whole numbers quickly.
-/
namespace LerProof
open DecoderProof

/-! ## Chosen masks -/

/-- Number `i` and no other. -/
def only (i : Nat) : Choice := fun j => decide (j = i)

theorem pick_congr {ds : List Nat} {x y : Choice} (h : ∀ i < ds.length, x i = y i) : pick ds x = pick ds y := by
  induction ds generalizing x y with
  | nil => rfl
  | cons d ds ih =>
    simp only [pick, h 0 (by simp), ih fun i hi => h (i + 1) (by simpa using hi)]

theorem pick_only (ds : List Nat) (i : Nat) : pick ds (only i) = ds.getD i 0 := by
  induction ds generalizing i with
  | nil => simp [pick]
  | cons d ds ih =>
    cases i with
    | zero =>
      have rest : (fun j => only 0 (j + 1)) = quiet := funext fun j => by simp [only, quiet]
      rw [pick, rest, pick_quiet]; simp [only]
    | succ i =>
      have rest : (fun j => only (i + 1) (j + 1)) = only i := funext fun j => by simp [only]
      rw [pick, rest, ih]; simp [only]

/-- What the numbers of a list pick together. -/
theorem pick_picked (ds : List Nat) {F : List Nat} (hF : F.Nodup) :
    pick ds (picked F) = F.foldr (fun i s => ds.getD i 0 ^^^ s) 0 := by
  induction F with
  | nil => exact pick_quiet ds
  | cons i F ih =>
    obtain ⟨hi, hF⟩ := List.nodup_cons.1 hF
    have split : picked (i :: F) = fun j => only i j ^^ picked F j := funext fun j => by
      by_cases e : j = i
      · subst e; simp [picked, only, hi]
      · simp [picked, only, e]
    rw [split, pick_xor, pick_only, ih hF]; rfl

/-- A bit of the result comes from some mask that was picked. -/
theorem exists_of_pick {ds : List Nat} {y : Choice} {k : Nat} (h : (pick ds y).testBit k = true) :
    ∃ i < ds.length, y i = true ∧ (ds.getD i 0).testBit k = true := by
  induction ds generalizing y with
  | nil => simp [pick] at h
  | cons d ds ih =>
    rw [pick, Nat.testBit_xor] at h
    by_cases rest : (pick ds fun i => y (i + 1)).testBit k = true
    · obtain ⟨i, hi, hy, hb⟩ := ih rest
      exact ⟨i + 1, by simpa using hi, hy, by simpa using hb⟩
    · rw [Bool.not_eq_true] at rest
      rw [rest, Bool.xor_false] at h
      cases h0 : y 0 <;> rw [h0] at h
      · simp at h
      · exact ⟨0, by simp, h0, by simpa using h⟩

/-- Picking images under a linear map. -/
theorem pick_map {f : Nat → Nat} (zero : f 0 = 0) (add : ∀ a b, f (a ^^^ b) = f a ^^^ f b) (ds : List Nat) (y : Choice) :
    pick (ds.map f) y = f (pick ds y) := by
  induction ds generalizing y with
  | nil => exact zero.symm
  | cons d ds ih => simp only [List.map_cons, pick, ih, add]; split <;> simp [zero]

/-! ## Logical operators -/

end LerProof
namespace DecoderProof.Graph
open LerProof
variable {G : Graph}

private theorem weight_trade (G : Graph) (x z : Choice) :
    G.weight (fun i => x i ^^ z i) + G.weight (fun i => z i && x i) = G.weight x + G.weight fun i => z i && !x i := by
  induction G generalizing x z with
  | nil => rfl
  | cons g G ih =>
    have := ih (fun i => x (i + 1)) fun i => z (i + 1)
    simp only [weight]
    by_cases a : x 0 = true <;> by_cases b : z 0 = true <;> simp [a, b] <;> omega

theorem syndrome_both (G : Graph) (x y : Choice) : G.syndrome (fun i => x i ^^ y i) = G.syndrome x ^^^ G.syndrome y := by
  simp only [syndrome_eq, pick_xor]

theorem observables_both (G : Graph) (x y : Choice) :
    G.observables (fun i => x i ^^ y i) = G.observables x ^^^ G.observables y := by
  simp only [observables_eq, pick_xor]

/-- **Exchange.**  Let `z` flip no detector.  A correction within `κ` of the lightest one has at most half of the weight of `z`,
up to `κ`: otherwise it could exchange its edges in `z` for the others. -/
theorem Best.exchange {s κ : Nat} {x z : Choice} (hx : G.Best s x κ) (hz : G.syndrome z = 0) :
    G.weight (fun i => z i && x i) ≤ G.weight (fun i => z i && !x i) + κ := by
  have := hx.2 (fun i => x i ^^ z i) (by rw [syndrome_both, hx.1, hz, Nat.xor_zero])
  have := weight_trade G x z
  omega

/-- An irreducible logical operator: a set of edges that flips no detector but some observable, and no other part of it than
the empty one flips no detector. -/
structure Logical (G : Graph) (z : Choice) : Prop where
  inside : ∀ i, z i = true → i < G.length
  closed : G.syndrome z = 0
  flips : G.observables z ≠ 0
  small : ∀ y : Choice, (∀ i, y i = true → z i = true) → G.syndrome y = 0 → y = quiet ∨ y = z

private theorem tot_lt {m i : Nat} {f g : Nat → Nat} (h : ∀ j, f j ≤ g j) (hi : i < m) (lt : f i < g i) :
    tot m f < tot m g := by
  induction m with
  | zero => omega
  | succ m ih =>
    have := h m
    simp only [tot]
    by_cases e : i = m
    · subst e
      have := tot_mono (m := i) fun j _ => h j
      omega
    · have := ih (by omega)
      omega

/-- A set of edges that flips no detector but some observable has an irreducible part of this kind. -/
theorem exists_logical {x : Choice} (inside : ∀ i, x i = true → i < G.length) (closed : G.syndrome x = 0)
    (flips : G.observables x ≠ 0) : ∃ z, G.Logical z ∧ ∀ i, z i = true → x i = true := by
  by_cases small : ∀ y : Choice, (∀ i, y i = true → x i = true) → G.syndrome y = 0 → y = quiet ∨ y = x
  · exact ⟨x, ⟨inside, closed, flips, small⟩, fun _ h => h⟩
  simp only [Classical.not_forall, not_or] at small
  obtain ⟨y, part, hy, ⟨some, proper⟩⟩ := small
  have rest (i : Nat) (h : (x i ^^ y i) = true) : x i = true := by
    cases hx : x i
    · have := part i; simp_all
    · rfl
  have smaller (u : Choice) (hu : ∀ i, u i = true → x i = true) (i : Nat) (hx : x i = true) (hi : u i = false) :
      (tot G.length fun i => (u i).toNat) < tot G.length fun i => (x i).toNat :=
    tot_lt (i := i) (fun j => by have := hu j; cases h : u j <;> simp_all) (inside i hx) (by simp [hx, hi])
  by_cases o : G.observables y = 0
  · -- the rest flips the observable
    obtain ⟨i, hi⟩ : ∃ i, y i = true := by
      refine Classical.byContradiction fun h => some (funext fun i => ?_)
      cases hy : y i
      · rfl
      · exact absurd ⟨i, hy⟩ h
    have := smaller (fun i => x i ^^ y i) rest i (part i hi) (by simp [part i hi, hi])
    obtain ⟨z, hz, hp⟩ := exists_logical (x := fun i => x i ^^ y i) (fun i h => inside i (rest i h))
      (by rw [syndrome_both, closed, hy]; rfl) (by rw [observables_both, o, Nat.xor_zero]; exact flips)
    exact ⟨z, hz, fun i h => rest i (hp i h)⟩
  · obtain ⟨i, hx, hi⟩ : ∃ i, x i = true ∧ y i = false := by
      refine Classical.byContradiction fun h => proper (funext fun i => ?_)
      have := part i
      cases hx : x i <;> cases hy : y i <;> simp_all
    have := smaller y part i hx hi
    obtain ⟨z, hz, hp⟩ := exists_logical (fun i h => inside i (part i h)) hy o
    exact ⟨z, hz, fun i h => part i (hp i h)⟩
termination_by tot G.length fun i => (x i).toNat

private theorem weight_congr {x y : Choice} (h : ∀ i < G.length, x i = y i) : G.weight x = G.weight y := by
  induction G generalizing x y with
  | nil => rfl
  | cons g G ih => simp only [weight, h 0 (by simp), ih fun i hi => h (i + 1) (by simpa using hi)]

end DecoderProof.Graph
namespace LerProof
open DecoderProof
variable {G : Graph}

/-- **Half of a logical operator.**  If a decoder within the contract errs when the edges `y` have occurred, then some
irreducible logical operator has occurred by half: the other edges of `z` weigh no more than those in `y`, up to `κ`. -/
theorem _root_.DecoderProof.MinWeight.half {G : Graph} {D : Nat → Nat} {κ : Nat} (hD : MinWeight G D κ) {y : Choice}
    (err : D (G.syndrome y) ≠ G.observables y) :
    ∃ z, G.Logical z ∧ G.weight (fun i => z i && !y i) ≤ G.weight (fun i => z i && y i) + κ := by
  obtain ⟨x, hx, ho⟩ := hD _ ⟨y, rfl⟩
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
  have := hx.exchange hz.closed
  rw [show (fun i => z i && x i) = fun i => z i && !y i from funext fun i => by cases h : z i <;> simp [other, h],
    show (fun i => z i && !x i) = fun i => z i && y i from funext fun i => by cases h : z i <;> simp [other, h]] at this
  exact ⟨z, hz, this⟩

/-! ## From symptoms to edges -/

/-- Symptom number `i` flips what the edges in the mask `parts[i]` flip together. -/
structure Made (G : Graph) (parts dets obs : List Nat) : Prop where
  dets : dets = parts.map fun p => G.syndrome p.testBit
  obs : obs = parts.map fun p => G.observables p.testBit

theorem pick_bits_xor (ds : List Nat) (a b : Nat) :
    pick ds (a ^^^ b).testBit = pick ds a.testBit ^^^ pick ds b.testBit := by
  rw [← pick_xor]; exact congrArg _ (funext fun i => Nat.testBit_xor ..)

theorem pick_bits_zero (ds : List Nat) : pick ds (Nat.testBit 0) = 0 :=
  (congrArg _ (funext fun i => Nat.zero_testBit i)).trans (pick_quiet ds)

namespace Made
variable {G : Graph} {parts dets obs : List Nat} (h : Made G parts dets obs)
include h

/-- The detectors that the symptoms `y` flip, in terms of the edges. -/
theorem syndrome (y : Choice) : pick dets y = G.syndrome (pick parts y).testBit := by
  rw [h.dets]
  exact pick_map (f := fun p => G.syndrome p.testBit) (by simp only [Graph.syndrome_eq, pick_bits_zero])
    (fun a b => by simp only [Graph.syndrome_eq, pick_bits_xor]) parts y

theorem observables (y : Choice) : pick obs y = G.observables (pick parts y).testBit := by
  rw [h.obs]
  exact pick_map (f := fun p => G.observables p.testBit) (by simp only [Graph.observables_eq, pick_bits_zero])
    (fun a b => by simp only [Graph.observables_eq, pick_bits_xor]) parts y

/-- **Half of a logical operator**, for circuits.  The edges that occurred are the bits of `pick parts y`; by
`exists_of_pick` each of them belongs to a symptom that occurred. -/
theorem half {D : Nat → Nat} {κ : Nat} (hD : MinWeight G D κ) {y : Choice} (err : D (pick dets y) ≠ pick obs y) :
    ∃ z, G.Logical z ∧ G.weight (fun i => z i && !(pick parts y).testBit i)
      ≤ G.weight (fun i => z i && (pick parts y).testBit i) + κ :=
  hD.half (by rwa [← h.syndrome, ← h.observables])

end Made

/-- The same rule if the symptoms are the edges, in the same order. -/
theorem _root_.DecoderProof.MinWeight.half_same {G : Graph} {D : Nat → Nat} {κ : Nat} (hD : MinWeight G D κ) {dets obs : List Nat}
    (same : dets = G.map (·.dets) ∧ obs = G.map (·.obs)) {y : Choice} (err : D (pick dets y) ≠ pick obs y) :
    ∃ z, G.Logical z ∧ G.weight (fun i => z i && !y i) ≤ G.weight (fun i => z i && y i) + κ :=
  hD.half (by rwa [Graph.syndrome_eq, Graph.observables_eq, ← same.1, ← same.2])

/-! ## Few symptoms -/

/-- All sets of `k` numbers below `n`, as descending lists. -/
def subsets : Nat → Nat → List (List Nat)
  | _, 0 => [[]]
  | 0, _ + 1 => []
  | n + 1, k + 1 => (subsets n k).map (n :: ·) ++ subsets n (k + 1)

theorem mem_subsets {n k : Nat} {F : List Nat} (h : F ∈ subsets n k) : F.Nodup ∧ F.length = k ∧ ∀ i ∈ F, i < n := by
  induction n generalizing k F with
  | zero =>
    cases k with
    | zero => simp only [subsets, List.mem_singleton] at h; subst h; simp
    | succ k => simp [subsets] at h
  | succ n ih =>
    cases k with
    | zero => simp only [subsets, List.mem_singleton] at h; subst h; simp
    | succ k =>
      rw [subsets, List.mem_append, List.mem_map] at h
      rcases h with ⟨F, hF, rfl⟩ | h
      · obtain ⟨a, b, c⟩ := ih hF
        refine ⟨List.nodup_cons.2 ⟨fun h => Nat.lt_irrefl _ (c n h), a⟩, by simp [b], fun i hi => ?_⟩
        rcases List.mem_cons.1 hi with rfl | hi
        · exact Nat.lt_succ_self _
        · exact Nat.lt_succ_of_lt (c i hi)
      · obtain ⟨a, b, c⟩ := ih h
        exact ⟨a, b, fun i hi => Nat.lt_succ_of_lt (c i hi)⟩

private theorem subsets_grow {n k : Nat} {F : List Nat} (h : F ∈ subsets n k) : F ∈ subsets (n + 1) k := by
  cases k with
  | zero => simpa [subsets] using h
  | succ k => exact List.mem_append_right _ h

/-- Either the numbers below `n` that `y` chooses are one of the sets with fewer than `k` members, or `y` contains a set with
`k` members. -/
theorem few_or_many (n k : Nat) (y : Choice) :
    (∃ j < k, ∃ F ∈ subsets n j, ∀ i < n, y i = picked F i) ∨ ∃ F ∈ subsets n k, ∀ i ∈ F, y i = true := by
  induction n generalizing k with
  | zero =>
    cases k with
    | zero => exact .inr ⟨[], by simp [subsets], by simp⟩
    | succ k => exact .inl ⟨0, by omega, [], by simp [subsets], by simp⟩
  | succ n ih =>
    cases hy : y n
    · rcases ih k with ⟨j, hj, F, hF, h⟩ | ⟨F, hF, h⟩
      · refine .inl ⟨j, hj, F, subsets_grow hF, fun i hi => ?_⟩
        rcases Nat.lt_succ_iff_lt_or_eq.1 hi with hi | rfl
        · exact h i hi
        · have : i ∉ F := fun h => Nat.lt_irrefl _ ((mem_subsets hF).2.2 i h)
          simp [hy, picked, this]
      · exact .inr ⟨F, subsets_grow hF, h⟩
    · cases k with
      | zero => exact .inr ⟨[], by simp [subsets], by simp⟩
      | succ k =>
        rcases ih k with ⟨j, hj, F, hF, h⟩ | ⟨F, hF, h⟩
        · refine .inl ⟨j + 1, by omega, n :: F, List.mem_append_left _ (List.mem_map_of_mem hF), fun i hi => ?_⟩
          rcases Nat.lt_succ_iff_lt_or_eq.1 hi with hi | rfl
          · rw [h i hi]; simp [picked, Nat.ne_of_lt hi]
          · simp [hy, picked]
        · refine .inr ⟨n :: F, List.mem_append_left _ (List.mem_map_of_mem hF), fun i hi => ?_⟩
          rcases List.mem_cons.1 hi with rfl | hi
          · exact hy
          · exact h i hi

/-! ## The sums of a union bound -/

/-- `T ^ k / k!` -/
def power (T : Rat) : Nat → Rat
  | 0 => 1
  | k + 1 => T * power T k / ((k : Rat) + 1)

private theorem natCast_nonneg (k : Nat) : (0 : Rat) ≤ k := Rat.natCast_nonneg

private theorem power_succ (T : Rat) (k : Nat) : ((k : Rat) + 1) * power T (k + 1) = T * power T k := by
  have := natCast_nonneg k
  rw [power, Rat.div_def, Rat.mul_comm, Rat.mul_assoc, Rat.inv_mul_cancel _ (by grind), Rat.mul_one]

private theorem power_nonneg {T : Rat} (hT : 0 ≤ T) (k : Nat) : 0 ≤ power T k := by
  induction k with
  | zero => exact (by decide : (0 : Rat) ≤ 1)
  | succ k ih =>
    have := natCast_nonneg k
    have := Rat.mul_nonneg hT ih
    rw [power, Rat.div_def]
    exact Rat.mul_nonneg this (Rat.le_of_lt (Rat.inv_pos.2 (by grind)))

/-- The first two terms of the binomial theorem. -/
private theorem power_add {T a : Rat} (hT : 0 ≤ T) (ha : 0 ≤ a) (k : Nat) :
    a * power T k + power T (k + 1) ≤ power (T + a) (k + 1) := by
  induction k with
  | zero =>
    have h₁ := power_succ T 0
    have h₂ := power_succ (T + a) 0
    simp only [power] at h₁ h₂ ⊢
    grind
  | succ k ih =>
    have k0 := natCast_nonneg k
    have h₁ := power_succ T k
    have h₂ := power_succ T (k + 1)
    have h₃ := power_succ (T + a) (k + 1)
    have cast : ((k + 1 : Nat) : Rat) = (k : Rat) + 1 := by grind
    rw [cast] at h₂ h₃
    have step := Rat.mul_le_mul_of_nonneg_left ih (show 0 ≤ T + a by grind)
    have rest := Rat.mul_nonneg (Rat.mul_nonneg ha ha) (power_nonneg hT k)
    refine Rat.le_of_mul_le_mul_left (c := (k : Rat) + 1 + 1) ?_ (by grind)
    rw [h₃]
    refine Rat.le_trans ?_ step
    have e : (T + a) * (a * power T k + power T (k + 1))
        = a * (T * power T k) + T * power T (k + 1) + a * power T (k + 1) + a * a * power T k := by grind
    rw [e, ← h₁, ← h₂]
    grind

/-- The products of `k` different numbers add up to at most `T ^ k / k!`, where `T` is the sum of all numbers. -/
theorem subsets_le {q : Nat → Rat} (hq : ∀ i, 0 ≤ q i) (n k : Nat) :
    rsum (subsets n k) (wgt q) ≤ power (rsum (List.range n) q) k := by
  have total (n : Nat) : 0 ≤ rsum (List.range n) q := rsum_nonneg fun i _ => hq i
  induction n generalizing k with
  | zero =>
    cases k with
    | zero => simp [subsets, rsum, wgt, power, Rat.add_zero]
    | succ k => simpa [subsets, rsum] using power_nonneg (Rat.le_refl (a := 0)) (k + 1)
  | succ n ih =>
    cases k with
    | zero => simp [subsets, rsum, wgt, power, Rat.add_zero]
    | succ k =>
      have here := Rat.mul_le_mul_of_nonneg_left (ih k) (hq n)
      have later := ih (k + 1)
      have sum := power_add (total n) (hq n) k
      have more : rsum (List.range (n + 1)) q = rsum (List.range n) q + q n := by
        rw [List.range_succ, rsum_append]; simp [rsum, Rat.add_zero]
      rw [subsets, rsum_append, rsum_map, more]
      simp only [wgt, rsum_mul]
      grind

/-- At least `k` symptoms occur with probability at most `T ^ k / k!`, where `T` is the sum of all prices. -/
theorem Symptoms.many {C : Circuit} {dets obs : List Nat} {price : Nat → Rat} (h : Symptoms C dets obs price) (n k : Nat) :
    h.Pr (fun y => ∃ F ∈ subsets n k, ∀ i ∈ F, y i = true) ≤ power (rsum (List.range n) price) k :=
  Rat.le_trans (h.cover _ fun _ ⟨F, hF, all⟩ => ⟨F, hF, (mem_subsets hF).1, all⟩) (subsets_le h.price_nonneg n k)

/-! ## Whole numbers -/

/-- `f n`, but the kernel computes the number `n` first.  This keeps the arguments of a loop small. -/
noncomputable def force {α : Type} (n : Nat) (f : Nat → α) : α := Nat.rec (f 0) (fun m _ => f (Nat.succ m)) n

theorem force_eq {α : Type} (n : Nat) (f : Nat → α) : force n f = f n := by cases n <;> rfl

/-- Sum over the sets of the products of the numbers `a i`. -/
def products (a : Nat → Nat) (𝓕 : List (List Nat)) : Nat :=
  𝓕.foldr (fun F s => F.foldr (fun i p => a i * p) 1 + s) 0

/-- If all sets have `k` members, the sum of a union bound is a whole number over the denominator `den ^ k`. -/
theorem rsum_wgt {price : Nat → Rat} {a : Nat → Nat} {den k : Nat} (h : ∀ i, price i = (a i : Rat) / den)
    {𝓕 : List (List Nat)} (hk : ∀ F ∈ 𝓕, F.length = k) : rsum 𝓕 (wgt price) = (products a 𝓕 : Rat) / (den ^ k : Nat) := by
  have one (F : List Nat) : wgt price F = (F.foldr (fun i p => a i * p) 1 : Nat) / ((den ^ F.length : Nat) : Rat) := by
    induction F with
    | nil => simp only [wgt, List.foldr_nil, List.length_nil, Nat.pow_zero]; grind
    | cons i F ih =>
      rw [wgt, ih, h, List.foldr_cons, List.length_cons, Nat.pow_succ]
      simp only [Rat.natCast_mul, Rat.div_def, Rat.inv_mul_rev]
      grind
  induction 𝓕 with
  | nil => simp [rsum, products, Rat.div_def, Rat.zero_mul]
  | cons F 𝓕 ih =>
    rw [rsum, ih fun F hF => hk F (by simp [hF]), one, hk F (by simp)]
    simp only [products, List.foldr_cons, Rat.natCast_add, Rat.div_def]
    grind

end LerProof
