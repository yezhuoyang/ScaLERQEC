import LerProof.Chain
import LerProof.Prob
/-!
# One bound for every distance

A matching graph has *levels* if each edge leads to the same or to a neighbouring level, from the near side (level 0) to
the far side (level `d`).  At each place at most `f` edges go one level forward, `g` stay on the level and `b` go back.
Then one inequality between numbers, `f μ + g + (b - 1) / μ ≤ m` with `μ ≥ 1`, bounds the probability that a smallest set
of edges with the same ends as the errors differs from them at the near side (`every_distance`): for every number of
places and every `d`, if each edge is an error with probability at most `p ≤ 1 / (4 m²)`.  About a decoder only its promise
is used: its answer comes from a smallest set (`Net.Fewest`).

The steps: such a pair contains a chain from side to side of which the errors cover half (`covers_half`), all chains
together cost at most `s c μ / μ ^ d` (`Leveled.starts_le`), because a chain never turns straight back, and a chain with
`l` edges has at most `2 ^ l` halves (`halves_le`).
-/
namespace LerProof
open DecoderProof

/-! ## Numbers -/

theorem rsum_le_length {α : Type} {l : List α} {h : α → Rat} {B : Rat} (hl : ∀ x ∈ l, h x ≤ B) :
    rsum l h ≤ l.length * B := by
  induction l with
  | nil => simp [Rat.zero_mul]
  | cons x l ih =>
    have h1 := hl x (by simp)
    have h2 := ih fun y hy => hl y (by simp [hy])
    simp only [rsum_cons, List.length_cons, Rat.natCast_add]
    grind

theorem pow_le_one {x : Rat} (h₀ : 0 ≤ x) (h₁ : x ≤ 1) (n : Nat) : x ^ n ≤ 1 := by
  induction n with
  | zero => rw [Rat.pow_zero]; exact Rat.le_refl
  | succ n ih =>
    have := Rat.mul_le_mul_of_nonneg_right ih h₀
    rw [Rat.pow_succ]; grind

/-- A larger exponent gives a smaller power of a number up to one. -/
theorem pow_anti {x : Rat} (h₀ : 0 ≤ x) (h₁ : x ≤ 1) {k n : Nat} (h : k ≤ n) : x ^ n ≤ x ^ k := by
  induction h with
  | refl => exact Rat.le_refl
  | @step n _ ih =>
    have := Rat.mul_le_mul_of_nonneg_left h₁ (Rat.pow_nonneg (n := n) h₀)
    rw [Nat.succ_eq_add_one, Rat.pow_succ]; grind

theorem mul_pow (x y : Rat) (n : Nat) : (x * y) ^ n = x ^ n * y ^ n := by
  induction n with
  | zero => simp only [Rat.pow_zero, Rat.mul_one]
  | succ n ih => rw [Rat.pow_succ, Rat.pow_succ, Rat.pow_succ, ih]; grind

theorem pow_add (x : Rat) (k n : Nat) : x ^ (k + n) = x ^ k * x ^ n := by
  induction n with
  | zero => rw [Nat.add_zero, Rat.pow_zero, Rat.mul_one]
  | succ n ih => rw [← Nat.add_assoc, Rat.pow_succ, Rat.pow_succ, ih]; grind

/-! ## Lists without repetitions -/

theorem nodup_flatMap {α β : Type} {l : List α} {f : α → List β} (hl : l.Nodup) (each : ∀ a ∈ l, (f a).Nodup)
    (apart : ∀ a ∈ l, ∀ a' ∈ l, ∀ x ∈ f a, x ∈ f a' → a = a') : (l.flatMap f).Nodup := by
  refine List.pairwise_flatMap.2 ⟨each, ?_⟩
  induction l with
  | nil => exact .nil
  | cons a l ih =>
    obtain ⟨ha, hl⟩ := List.nodup_cons.1 hl
    refine List.pairwise_cons.2 ⟨fun a' ha' x hx y hy e => ?_, ih hl (fun b hb => each b (by simp [hb]))
      fun b hb b' hb' => apart b (by simp [hb]) b' (by simp [hb'])⟩
    subst e
    exact ha (apart a (by simp) a' (by simp [ha']) x hx hy ▸ ha')

theorem nodup_map {α β : Type} {l : List α} {f : α → β} (hl : l.Nodup) (inj : ∀ a ∈ l, ∀ a' ∈ l, f a = f a' → a = a') :
    (l.map f).Nodup := by
  induction l with
  | nil => exact .nil
  | cons a l ih =>
    obtain ⟨ha, hl⟩ := List.nodup_cons.1 hl
    rw [List.map_cons, List.nodup_cons]
    refine ⟨fun h => ?_, ih hl fun b hb b' hb' => inj b (by simp [hb]) b' (by simp [hb'])⟩
    obtain ⟨a', ha', e⟩ := List.mem_map.1 h
    exact ha (inj a' (by simp [ha']) a (by simp) e ▸ ha')

/-! ## One step -/

/-- The one inequality.  From a place with the value `M`, `x` steps lead forward, `y` stay on the level and `z` go back,
and one of the numbers is smaller than allowed, because the chain does not go back over the edge it came from. -/
theorem one_step {μ ν c M : Rat} {f g b x y z : Nat} (inv : μ * ν = 1) (hμ : 1 ≤ μ) (hc : 0 ≤ c) (hM : 0 ≤ M)
    (close : c * (f * μ + g + (b - 1) * ν) ≤ 1)
    (h : x + 1 ≤ f ∧ y ≤ g ∧ z ≤ b ∨ x ≤ f ∧ y + 1 ≤ g ∧ z ≤ b ∨ x ≤ f ∧ y ≤ g ∧ z + 1 ≤ b) :
    x * (c * (M * μ)) + y * (c * M) + z * (c * (M * ν)) ≤ M := by
  have hν : 0 ≤ ν := by
    apply Rat.not_lt.1; intro neg
    have := Rat.mul_le_mul_of_nonneg_right hμ (c := -ν) (by grind)
    grind
  have hν' : ν ≤ 1 := by
    have := Rat.mul_le_mul_of_nonneg_right hμ hν
    grind
  have cast : ∀ {i j : Nat}, i ≤ j → (i : Rat) ≤ j := fun h => by exact_mod_cast h
  have key : x * μ + y + z * ν ≤ f * μ + g + (b - 1) * ν := by
    have hμ0 : 0 ≤ μ := by grind
    rcases h with ⟨h₁, h₂, h₃⟩ | ⟨h₁, h₂, h₃⟩ | ⟨h₁, h₂, h₃⟩ <;>
      have a := Rat.mul_le_mul_of_nonneg_right (cast h₁) hμ0 <;>
      have b := cast h₂ <;>
      have c := Rat.mul_le_mul_of_nonneg_right (cast h₃) hν <;>
      simp only [Rat.natCast_add, show ((1 : Nat) : Rat) = 1 from rfl] at a b c <;> grind
  have := Rat.mul_le_mul_of_nonneg_left (Rat.le_trans (Rat.mul_le_mul_of_nonneg_left key hc) close) hM
  grind

/-! ## Graphs with levels -/

/-- Edge `i` joins `a` and `c`. -/
def Net.joins (N : Net) (i a c : Nat) : Bool :=
  decide (i < N.m) && ((N.u i == a && N.v i == c) || (N.v i == a && N.u i == c))

namespace Net
variable {N : Net}

theorem joins_lt {i a c : Nat} (h : N.joins i a c = true) : i < N.m := of_decide_eq_true (Bool.and_eq_true_iff.1 h).1

theorem joins_symm {i a c : Nat} : N.joins i a c = N.joins i c a := by
  simp only [joins]; grind

theorem Uses.joins {t : Dart} (h : N.Uses t) : N.joins t.i t.a t.b = true := by
  obtain ⟨h₁, h₂, _⟩ := h
  simp only [Net.joins]; grind

end Net

/-- Levels on a graph, with a list of the edges at each place and the places where they lead: at most `f` forward, `g` on
the level, `b` back.  At most `s` edges leave the near side. -/
structure Leveled (N : Net) (d f g b s : Nat) where
  level : Nat → Nat
  first : List (Nat × Nat)
  up : Nat → List (Nat × Nat)
  flat : Nat → List (Nat × Nat)
  down : Nat → List (Nat × Nat)
  far : level N.far = d
  near : level N.near = 0
  first_le : first.length ≤ s
  up_le : ∀ a < N.n, (up a).length ≤ f
  flat_le : ∀ a < N.n, (flat a).length ≤ g
  down_le : ∀ a < N.n, (down a).length ≤ b
  first_level : ∀ x ∈ first, level x.2 = 1
  up_level : ∀ a < N.n, ∀ x ∈ up a, level x.2 = level a + 1
  flat_level : ∀ a < N.n, ∀ x ∈ flat a, level x.2 = level a
  down_level : ∀ a < N.n, ∀ x ∈ down a, level x.2 + 1 = level a
  first_all : ∀ i c, N.joins i N.near c = true → (i, c) ∈ first
  all : ∀ a < N.n, ∀ i c, N.joins i a c = true → (i, c) ∈ up a ++ flat a ++ down a

namespace Leveled
variable {N : Net} {d f g b s : Nat} (L : Leveled N d f g b s)

/-- The edges at `a` without `e`. -/
def go (e a : Nat) (l : List (Nat × Nat)) : List (Nat × Nat) := l.filter fun x => x.1 != e && N.joins x.1 a x.2

/-- The edges of each way from `a` to the far side with at most `n` steps that does not begin with `e`, never turns
straight back and does not pass the near side. -/
def ways : Nat → Nat → Nat → List (List Nat)
  | 0, _, a => if a = N.far then [[]] else []
  | n + 1, e, a =>
    if a = N.far then [[]] else if a = N.near then [] else
      (go (N := N) e a (L.up a ++ L.flat a ++ L.down a)).flatMap fun x => (ways n x.1 x.2).map (x.1 :: ·)

/-- The ways from the near side. -/
def starts (n : Nat) : List (List Nat) :=
  (go (N := N) N.m N.near L.first).flatMap fun x => (L.ways n x.1 x.2).map (x.1 :: ·)

/-- What the ways cost if each step costs `c`. -/
def cost (c : Rat) (n e a : Nat) : Rat := rsum (L.ways n e a) fun T => c ^ T.length

variable {L}

theorem cost_steps (c : Rat) (l : List (Nat × Nat)) (n : Nat) :
    (rsum (l.flatMap fun x => (L.ways n x.1 x.2).map (x.1 :: ·)) fun T => c ^ T.length) =
      rsum l fun x => c * L.cost c n x.1 x.2 := by
  rw [rsum_flatMap]
  refine rsum_congr fun x _ => ?_
  rw [rsum_map, cost, ← rsum_mul]
  refine rsum_congr fun T _ => ?_
  rw [List.length_cons, Rat.pow_succ, Rat.mul_comm]

theorem go_le {e a : Nat} {l : List (Nat × Nat)} : (go (N := N) e a l).length ≤ l.length := List.length_filter_le ..

/-- The edge that the chain came from is left out. -/
theorem go_lt {e a c : Nat} {l : List (Nat × Nat)} (h : (e, c) ∈ l) : (go (N := N) e a l).length + 1 ≤ l.length :=
  List.length_filter_lt_length_iff_exists.2 ⟨_, h, by simp⟩

theorem mem_go {e a : Nat} {l : List (Nat × Nat)} {x : Nat × Nat} :
    x ∈ go (N := N) e a l ↔ x ∈ l ∧ x.1 ≠ e ∧ N.joins x.1 a x.2 = true := by
  simp [go]

theorem inside (hN : N.Ok) {i a c : Nat} (h : N.joins i a c = true) : a ≤ N.near := by
  simp only [Net.joins, Bool.and_eq_true, decide_eq_true_eq, Bool.or_eq_true, beq_iff_eq] at h
  have := hN.u_le i h.1; have := hN.v_le i h.1; grind

/-- **The invariant**: the ways from a place to the far side cost at most `μ ^ level / μ ^ d`. -/
theorem cost_le (hN : N.Ok) {μ ν c : Rat} (inv : μ * ν = 1) (hμ : 1 ≤ μ) (hc : 0 ≤ c)
    (close : c * (f * μ + g + (b - 1) * ν) ≤ 1) (n : Nat) :
    ∀ e a c', N.joins e a c' = true → L.cost c n e a * μ ^ d ≤ μ ^ L.level a := by
  have pos : ∀ k, 0 ≤ μ ^ k := fun k => Rat.pow_nonneg (by grind)
  have atFar : ∀ {a}, a = N.far → rsum [([] : List Nat)] (fun T => c ^ T.length) * μ ^ d ≤ μ ^ L.level a := by
    rintro a rfl
    rw [L.far, rsum_cons, rsum_nil, List.length_nil, Rat.pow_zero, Rat.add_zero, Rat.one_mul]; exact Rat.le_refl
  induction n with
  | zero =>
    intro e a c' _
    rw [cost, ways]; split
    · exact atFar ‹_›
    · rw [rsum_nil, Rat.zero_mul]; exact pos _
  | succ n ih =>
    intro e a c' he
    rw [cost, ways]; split
    · exact atFar ‹_›
    split
    · rw [rsum_nil, Rat.zero_mul]; exact pos _
    have ha : a < N.n := by have := inside hN he; grind
    rw [cost_steps, go, List.filter_append, List.filter_append, rsum_append, rsum_append]
    change (rsum (go (N := N) e a (L.up a)) _ + rsum (go (N := N) e a (L.flat a)) _ +
      rsum (go (N := N) e a (L.down a)) _) * _ ≤ _
    have part : ∀ (l : List (Nat × Nat)) (B : Rat), (∀ x ∈ l, μ ^ L.level x.2 = B) →
        rsum (go (N := N) e a l) (fun x => c * L.cost c n x.1 x.2) * μ ^ d ≤ (go (N := N) e a l).length * (c * B) := by
      intro l B hl
      rw [Rat.mul_comm, ← rsum_mul]
      refine rsum_le_length fun x hx => ?_
      obtain ⟨hx, _, hj⟩ := mem_go.1 hx
      have := Rat.mul_le_mul_of_nonneg_left (ih x.1 x.2 a (Net.joins_symm ▸ hj)) hc
      rw [hl x hx] at this; grind
    have p₁ := part (L.up a) (μ ^ L.level a * μ) fun x hx => by rw [L.up_level a ha x hx, Rat.pow_succ]
    have p₂ := part (L.flat a) (μ ^ L.level a) fun x hx => by rw [L.flat_level a ha x hx]
    have p₃ := part (L.down a) (μ ^ L.level a * ν) fun x hx => by
      rw [← L.down_level a ha x hx, Rat.pow_succ, Rat.mul_assoc, inv, Rat.mul_one]
    have u := L.up_le a ha; have v := L.flat_le a ha; have w := L.down_le a ha
    have u' := go_le (N := N) (e := e) (a := a) (l := L.up a)
    have v' := go_le (N := N) (e := e) (a := a) (l := L.flat a)
    have w' := go_le (N := N) (e := e) (a := a) (l := L.down a)
    have := one_step (x := (go (N := N) e a (L.up a)).length) (y := (go (N := N) e a (L.flat a)).length)
      (z := (go (N := N) e a (L.down a)).length) (f := f) (g := g) (b := b) inv hμ hc (pos (L.level a)) close (by
        rcases List.mem_append.1 (L.all a ha e c' he) with h | h
        · rcases List.mem_append.1 h with h | h
          · have := go_lt (N := N) (a := a) h; omega
          · have := go_lt (N := N) (a := a) h; omega
        · have := go_lt (N := N) (a := a) h; omega)
    grind

/-- All chains from side to side together. -/
theorem starts_le (hN : N.Ok) {μ ν c : Rat} (inv : μ * ν = 1) (hμ : 1 ≤ μ) (hc : 0 ≤ c)
    (close : c * (f * μ + g + (b - 1) * ν) ≤ 1) (n : Nat) :
    (rsum (L.starts n) fun T => c ^ T.length) * μ ^ d ≤ s * (c * μ) := by
  rw [starts, cost_steps, Rat.mul_comm, ← rsum_mul]
  have cμ : 0 ≤ c * μ := Rat.mul_nonneg hc (by grind)
  refine Rat.le_trans (rsum_le_length (B := c * μ) fun x hx => ?_) (Rat.mul_le_mul_of_nonneg_right ?_ cμ)
  · obtain ⟨hx, _, hj⟩ := mem_go.1 hx
    have := Rat.mul_le_mul_of_nonneg_left (cost_le (L := L) hN inv hμ hc close n x.1 x.2 _ (Net.joins_symm ▸ hj)) hc
    rw [L.first_level x hx, Rat.pow_succ, Rat.pow_zero, Rat.one_mul] at this; grind
  · exact_mod_cast Nat.le_trans go_le L.first_le

/-! ## Chains are ways -/

open Net (edges places)

theorem mem_ways (hN : N.Ok) {T : List Dart} {n e a : Nat} (hT : N.Walk a T N.far) (hn : (edges T).Nodup)
    (he : e ∉ edges T) (hl : T.length ≤ n) (ha : a ≠ N.near) : edges T ∈ L.ways n e a := by
  induction T generalizing n e a with
  | nil => cases hT; cases n <;> simp [ways]
  | cons t T ih =>
    obtain ⟨use, rfl, rest⟩ := hT
    cases n with
    | zero => simp at hl
    | succ n =>
      have join := use.joins
      have bound := inside hN join
      have hf : t.a ≠ N.far := use.2.2.1
      rw [ways, if_neg hf, if_neg ha]
      simp only [edges, List.map_cons, List.nodup_cons, List.mem_cons, not_or] at hn he
      refine List.mem_flatMap.2 ⟨(t.i, t.b), mem_go.2 ⟨L.all t.a (by grind) _ _ join, Ne.symm he.1, join⟩, ?_⟩
      exact List.mem_map.2 ⟨_, ih rest hn.2 hn.1 (by simpa using hl) use.2.2.2, rfl⟩

theorem mem_starts (hN : N.Ok) {T : List Dart} {n : Nat} (hT : N.Walk N.near T N.far) (hn : (edges T).Nodup)
    (hl : T.length ≤ n + 1) : edges T ∈ L.starts n := by
  cases T with
  | nil => exact (Nat.succ_ne_self N.n hT).elim
  | cons t T =>
    obtain ⟨use, ha, rest⟩ := hT
    have join := ha ▸ use.joins
    simp only [edges, List.map_cons, List.nodup_cons] at hn
    refine List.mem_flatMap.2 ⟨(t.i, t.b), mem_go.2 ⟨L.first_all _ _ join, Nat.ne_of_lt use.1, join⟩, ?_⟩
    exact List.mem_map.2 ⟨_, mem_ways hN rest hn.2 hn.1 (by simpa using hl) use.2.2.2, rfl⟩

/-- A chain has at least `d` steps. -/
theorem length_ge (hN : N.Ok) {T : List Dart} {a : Nat} (hT : N.Walk a T N.far) : d ≤ L.level a + T.length := by
  induction T generalizing a with
  | nil => cases hT; rw [L.far]; omega
  | cons t T ih =>
    obtain ⟨use, rfl, rest⟩ := hT
    have join := use.joins
    have := ih rest
    have : L.level t.b ≤ L.level t.a + 1 := by
      by_cases h : t.a = N.near
      · rw [L.first_level _ (L.first_all _ _ (h ▸ join))]; omega
      · have bound := inside hN join
        have ha : t.a < N.n := by have := use.2.2.1; grind
        rcases List.mem_append.1 (L.all t.a ha _ _ join) with h | h
        · rcases List.mem_append.1 h with h | h
          · exact Nat.le_of_eq (L.up_level _ ha _ h)
          · have := L.flat_level _ ha _ h; simp only at this; omega
        · have := L.down_level _ ha _ h; simp only at this; omega
    rw [List.length_cons]; omega

end Leveled

/-! ## The errors cover half of a chain -/

open Net (edges places)

theorem Net.bd_split (N : Net) (p : Nat → Bool) (l : List Nat) (a : Nat) :
    N.bd l a = (N.bd (l.filter p) a ^^ N.bd (l.filter fun i => !p i) a) := by
  induction l with
  | nil => rfl
  | cons i l ih =>
    cases h : p i <;> simp only [List.filter_cons, h, Net.bd, ih, Bool.not_true, Bool.not_false, if_true,
      Bool.false_eq_true, if_false] <;> cases N.inc i a <;> simp

theorem length_split (p : Nat → Bool) (l : List Nat) :
    (l.filter p).length + (l.filter fun i => !p i).length = l.length := by
  induction l with
  | nil => rfl
  | cons i l ih => cases h : p i <;> simp [h] <;> omega

theorem Net.len_unit {N : Net} (unit : ∀ i < N.m, N.w i = 1) {l : List Nat} (h : ∀ i ∈ l, i < N.m) :
    N.len l = l.length := by
  induction l with
  | nil => rfl
  | cons i l ih => rw [Net.len, unit i (h i (by simp)), ih fun j hj => h j (by simp [hj]), List.length_cons]; omega

/-- **Line 6.**  If a smallest set with the same ends differs from the errors `e` at the near side, then a chain leads
from the near to the far side, and at least half of its edges are errors. -/
theorem covers_half {N : Net} (hN : N.Ok) (unit : ∀ i < N.m, N.w i = 1) {e : Choice} (he : N.Bad 0 e) :
    ∃ T, N.Walk N.near T N.far ∧ (edges T).Nodup ∧ T.length ≤ N.m ∧
      (edges T).length ≤ 2 * ((edges T).filter e).length := by
  obtain ⟨x, light, same, other⟩ := he
  obtain ⟨T, hT, hn, _, hz, hl⟩ := Net.trail hN (fun i => e i ^^ x i)
    (fun a ha => by rw [Net.odd_xor, same a ha, Bool.xor_self])
    (by rw [Net.odd_xor]; revert other; cases N.odd x N.near <;> cases N.odd e N.near <;> simp)
  refine ⟨T, hT, hn, hl, ?_⟩
  have lt := hT.lt
  have one : ∀ i ∈ edges T, (!e i) = x i := fun i hi => by
    obtain ⟨t, ht, rfl⟩ := List.mem_map.1 hi
    have := hz t ht; revert this; cases e t.i <;> cases x t.i <;> simp
  have ends : ∀ a < N.n, N.bd ((edges T).filter fun i => !e i) a = N.bd ((edges T).filter e) a := fun a ha => by
    have h₁ := hT.bd hN ha
    rw [Net.bd_split N e, beq_false_of_ne (by simp [Net.near]; omega), beq_false_of_ne (by simp [Net.far]; omega)] at h₁
    revert h₁; cases N.bd ((edges T).filter e) a <;> cases N.bd ((edges T).filter fun i => !e i) a <;> simp
  have most := Net.exchange light (hn.sublist List.filter_sublist)
    (fun i hi => by
      obtain ⟨h₁, h₂⟩ := List.mem_filter.1 hi
      exact ⟨lt i h₁, (one i h₁) ▸ h₂⟩)
    (fun i hi => lt i (List.mem_filter.1 hi).1) ends
  rw [Net.len_unit unit fun i hi => lt i (List.mem_filter.1 hi).1,
    Net.len_unit unit fun i hi => lt i (List.mem_filter.1 hi).1] at most
  have := length_split e (edges T)
  omega

/-! ## The halves of a chain -/

/-- All parts of a list. -/
def parts : List Nat → List (List Nat)
  | [] => [[]]
  | i :: T => parts T ++ (parts T).map (i :: ·)

theorem filter_mem_parts (e : Nat → Bool) (T : List Nat) : T.filter e ∈ parts T := by
  induction T with
  | nil => simp [parts]
  | cons i T ih => cases h : e i <;> simp [parts, h, ih]

theorem length_parts (T : List Nat) : (parts T).length = 2 ^ T.length := by
  induction T with
  | nil => rfl
  | cons i T ih => simp only [parts, List.length_append, List.length_map, ih, List.length_cons, Nat.pow_succ]; omega

/-- The parts with at least `k` elements and at least half of the list. -/
def halves (k : Nat) (T : List Nat) : List (List Nat) :=
  (parts T).filter fun F => decide (T.length ≤ 2 * F.length) && decide (k ≤ F.length)

theorem wgt_const (p : Rat) (F : List Nat) : wgt (fun _ => p) F = p ^ F.length := by
  induction F with
  | nil => rw [wgt, List.length_nil, Rat.pow_zero]
  | cons i F ih => rw [wgt, ih, List.length_cons, Rat.pow_succ, Rat.mul_comm]

/-- **Line 7.**  With `p = t h²`: the halves of a chain weigh at most `t ^ k` times `2 h` for each of its edges. -/
theorem halves_le {p t h : Rat} (ht : 0 ≤ t) (ht' : t ≤ 1) (hh : 0 ≤ h) (hh' : h ≤ 1) (hp : p = t * (h * h)) (k : Nat)
    (T : List Nat) : rsum (halves k T) (wgt fun _ => p) ≤ t ^ k * (2 * h) ^ T.length := by
  have tk := Rat.pow_nonneg (n := k) ht
  have hl := Rat.pow_nonneg (n := T.length) hh
  have each : ∀ F ∈ halves k T, wgt (fun _ => p) F ≤ t ^ k * h ^ T.length := fun F hF => by
    simp only [halves, List.mem_filter, Bool.and_eq_true, decide_eq_true_eq] at hF
    rw [wgt_const, hp, mul_pow, mul_pow, ← pow_add]
    have a := pow_anti ht ht' hF.2.2
    have b := pow_anti hh hh' (show T.length ≤ F.length + F.length by omega)
    exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_right a (Rat.pow_nonneg hh)) (Rat.mul_le_mul_of_nonneg_left b tk)
  have number : ((halves k T).length : Rat) ≤ 2 ^ T.length := by
    have := length_parts T ▸ List.length_filter_le
      (fun F : List Nat => decide (T.length ≤ 2 * F.length) && decide (k ≤ F.length)) (parts T)
    exact_mod_cast this
  refine Rat.le_trans (rsum_le_length each) ?_
  have := Rat.mul_le_mul_of_nonneg_right number (Rat.mul_nonneg tk hl)
  rw [mul_pow]; grind

/-! ## The theorem -/

/-- The changes that the errors `e` leave: the detectors where an odd number of them ends. -/
def Net.changes (N : Net) (e : Choice) : Choice := fun a => decide (a < N.n) && N.odd e a

/-- **The promise** of a decoder.  For the changes of any errors it gives no answer (`none`), or the value at the near side of
a set of edges that leaves the same changes, so that no set with these changes has fewer edges (if all weigh 1). -/
def Net.Fewest (N : Net) (D : Choice → Option Bool) : Prop :=
  ∀ e, D (N.changes e) = none ∨
    ∃ x, N.Light 0 x ∧ (∀ a < N.n, N.odd x a = N.odd e a) ∧ D (N.changes e) = some (N.odd x N.near)

/-- If such a decoder gives an answer, and not the value of the errors, then these are in `Bad`. -/
theorem Net.Fewest.le {N : Net} {D : Choice → Option Bool} (promise : N.Fewest D) {ps : List Rat} (law : Law ps) :
    Pr ps (fun e => ∃ c, D (N.changes e) = some c ∧ c ≠ N.odd e N.near) ≤ Pr ps (N.Bad 0) := by
  refine Pr_mono law fun e ⟨c, hc, ne⟩ => ?_
  rcases promise e with none | ⟨x, light, same, ans⟩
  · rw [none] at hc; cases hc
  · rw [ans] at hc; exact ⟨x, light, same, Option.some.inj hc ▸ ne⟩

/-- **The bound for every distance.**  Let `N` be a graph with levels up to `d`, with at most `f` edges forward, `g` on
the level and `b` back at each place, and `s` at the near side.  Let `f μ + g + (b - 1) / μ ≤ m` with `μ ≥ 1`, and let each
edge be an error, independently, with probability at most `p ≤ 1 / (4 m²)`.  Then the probability that a smallest set with
the same ends differs from the errors at the near side is at most `s μ / m · (4 m² p) ^ k / μ ^ d`, for `2 k ≤ d + 1`. -/
theorem every_distance {N : Net} (hN : N.Ok) (unit : ∀ i < N.m, N.w i = 1) {d f g b s : Nat} (L : Leveled N d f g b s)
    {μ m p : Rat} (hμ : 1 ≤ μ) (hf : 1 ≤ f) (hb : 1 ≤ b) (hm : f * μ + g + (b - 1) / μ ≤ m) (hp : 0 ≤ p)
    (small : 4 * m ^ 2 * p ≤ 1) {k : Nat} (hk : 2 * k ≤ d + 1) {ps : List Rat} (law : Law ps)
    (hps : ∀ i, ps.getD i 0 ≤ p) : Pr ps (N.Bad 0) ≤ s * (μ / m) * (4 * m ^ 2 * p) ^ k / μ ^ d := by
  have hμ0 : 0 < μ := by grind
  have ν0 : 0 < μ⁻¹ := Rat.inv_pos.2 hμ0
  have inv : μ * μ⁻¹ = 1 := Rat.mul_inv_cancel _ (by grind)
  have hm1 : 1 ≤ m := by
    have a : (1 : Rat) ≤ f := by exact_mod_cast hf
    have b' : (0 : Rat) ≤ b - 1 := by have : (1 : Rat) ≤ b := by exact_mod_cast hb
                                      grind
    have c : (0 : Rat) ≤ g := by exact_mod_cast Nat.zero_le g
    have := Rat.mul_le_mul_of_nonneg_right a (Rat.le_of_lt hμ0)
    have := Rat.mul_nonneg b' (Rat.le_of_lt ν0)
    rw [Rat.div_def] at hm; grind
  have m0 : 0 < m := by grind
  have minv : m * m⁻¹ = 1 := Rat.mul_inv_cancel _ (by grind)
  have mi0 : 0 < m⁻¹ := Rat.inv_pos.2 m0
  have mi1 : m⁻¹ ≤ 1 := by have := Rat.mul_le_mul_of_nonneg_right hm1 (Rat.le_of_lt mi0); grind
  have sq : m ^ 2 = m * m := by rw [Rat.pow_succ, Rat.pow_succ, Rat.pow_zero, Rat.one_mul]
  have close : m⁻¹ * (f * μ + g + (b - 1) * μ⁻¹) ≤ 1 := by
    have := Rat.mul_le_mul_of_nonneg_left hm (Rat.le_of_lt mi0)
    rw [Rat.div_def] at this; grind
  have t0 : 0 ≤ 4 * m ^ 2 * p := Rat.mul_nonneg (Rat.mul_nonneg (by decide) (Rat.pow_nonneg (Rat.le_of_lt m0))) hp
  have pt : p = 4 * m ^ 2 * p * (m⁻¹ / 2 * (m⁻¹ / 2)) := by rw [sq]; grind
  have two : 2 * (m⁻¹ / 2) = m⁻¹ := by grind
  refine Rat.le_trans (Pr_cover law (q := fun _ => p) hps ((L.starts N.m).flatMap (halves k)) fun e he => ?_) ?_
  · obtain ⟨T, hT, hn, hl, half⟩ := covers_half hN unit he
    have long := L.length_ge hN hT
    rw [L.near] at long
    have len : (edges T).length = T.length := List.length_map ..
    refine ⟨(edges T).filter e, List.mem_flatMap.2 ⟨_, Leveled.mem_starts hN hT hn (by omega), ?_⟩,
      hn.sublist List.filter_sublist, fun i hi => (List.mem_filter.1 hi).2⟩
    exact List.mem_filter.2 ⟨filter_mem_parts _ _, by simp only [Bool.and_eq_true, decide_eq_true_eq]; omega⟩
  · rw [rsum_flatMap]
    have each := rsum_le (l := L.starts N.m) fun T _ => halves_le t0 small (h := m⁻¹ / 2) (by grind) (by grind) pt k T
    rw [two, rsum_mul] at each
    have all := Leveled.starts_le (L := L) hN inv hμ (Rat.le_of_lt mi0) close N.m
    have pow : 0 < μ ^ d := Rat.pow_pos hμ0
    have pinv : μ ^ d * (μ ^ d)⁻¹ = 1 := Rat.mul_inv_cancel _ (by grind)
    have pi0 : 0 ≤ (μ ^ d)⁻¹ := Rat.le_of_lt (Rat.inv_pos.2 pow)
    refine Rat.le_trans each ?_
    have := Rat.mul_le_mul_of_nonneg_left (Rat.mul_le_mul_of_nonneg_right all pi0) (Rat.pow_nonneg (n := k) t0)
    rw [Rat.mul_assoc _ (μ ^ d), pinv, Rat.mul_one] at this
    refine Rat.le_trans this ?_
    rw [Rat.div_def, Rat.div_def]
    generalize (4 * m ^ 2 * p) ^ k = x
    generalize (μ ^ d)⁻¹ = y
    grind

end LerProof
