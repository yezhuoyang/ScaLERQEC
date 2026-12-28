import LerProof.EveryDistance
/-!
# The repetition code and the rotated surface code, for every distance

The noise: before each of `r` rounds each data qubit flips, and in these rounds each result of a check flips; one round
without errors follows.  A place of the graph is a check in one of the `r + 1` rounds.  A qubit that flips joins the
two checks beside it (or one check and a side), a flipped result joins the same check in two rounds.

* `repetition`: `d` qubits, one step forward, two on the level, one back.
* `surface`: the checks `Z` of the rotated surface code with odd `d`, two steps forward, two on the level, two back.

**Not proved here.**  The theorems of this file are about these two graphs, not about a circuit and not about a program.
Nothing in Lean says yet

* that a program which prepares the code, waits `r` rounds with these flips and measures the checks has the changes
  `Net.changes` and flips `Z̄` as `Net.odd e near` says.  A test compares both graphs with circuits of Stim, for
  `(d, r) = (3, 2)` and `(5, 3)`;
* that a program of a decoder keeps the promise `Net.Fewest` on these graphs.  Here it is a premise.  For the program
  `matching` the next file proves what is needed (`EveryMatching`).

The noise of a circuit, with errors of the gates, gives another graph with more edges.
-/
namespace LerProof
open DecoderProof

/-- Numbers in blocks of `e`. -/
theorem block_mod {e y : Nat} (t : Nat) (h : y < e) : (e * t + y) % e = y := by
  rw [Nat.mul_add_mod, Nat.mod_eq_of_lt h]

theorem block_div {e y : Nat} (t : Nat) (h : y < e) : (e * t + y) / e = t := by
  rw [Nat.mul_add_div (by omega), Nat.div_eq_of_lt h, Nat.add_zero]

theorem block_lt {e y t r : Nat} (h : y < e) (ht : t < r) : e * t + y < e * r := by
  have := Nat.mul_le_mul_left e (show t + 1 ≤ r from ht)
  rw [Nat.mul_add, Nat.mul_one] at this; omega

theorem Net.joins_iff {N : Net} {i a c : Nat} :
    N.joins i a c = true ↔ i < N.m ∧ (N.u i = a ∧ N.v i = c ∨ N.v i = a ∧ N.u i = c) := by
  simp [Net.joins]

/-! ## The repetition code -/

/-- The graph of the repetition code with `e + 1` qubits and `r` rounds with errors.  Place `e t + y` is check `y` in round
`t`.  In each round the first `e + 1` edges are the qubits, the others the results. -/
def repetition (e r : Nat) : Net where
  n := e * (r + 1)
  m := (2 * e + 1) * r
  u j :=
    if j % (2 * e + 1) = 0 then e * (r + 1) + 1
    else if j % (2 * e + 1) ≤ e then e * (j / (2 * e + 1)) + (j % (2 * e + 1) - 1)
    else e * (j / (2 * e + 1)) + (j % (2 * e + 1) - (e + 1))
  v j :=
    if j % (2 * e + 1) < e then e * (j / (2 * e + 1)) + j % (2 * e + 1)
    else if j % (2 * e + 1) = e then e * (r + 1)
    else e * (j / (2 * e + 1) + 1) + (j % (2 * e + 1) - (e + 1))
  w _ := 1

theorem repetition_ok (e r : Nat) : (repetition e r).Ok := by
  have key : ∀ j < (2 * e + 1) * r, j / (2 * e + 1) < r := fun j hj => Nat.div_lt_of_lt_mul hj
  have hx : ∀ j, j % (2 * e + 1) < 2 * e + 1 := fun j => Nat.mod_lt _ (by omega)
  constructor
  · intro j hj
    have t := key j hj; have x := hx j
    simp only [repetition, Net.near]
    split
    · omega
    split
    · have := block_lt (e := e) (y := j % (2 * e + 1) - 1) (by omega) (show j / (2 * e + 1) < r + 1 by omega); omega
    · have := block_lt (e := e) (y := j % (2 * e + 1) - (e + 1)) (by omega) (show j / (2 * e + 1) < r + 1 by omega); omega
  · intro j hj
    have t := key j hj; have x := hx j
    simp only [repetition, Net.near]
    split
    · have := block_lt (e := e) (y := j % (2 * e + 1)) (by omega) (show j / (2 * e + 1) < r + 1 by omega); omega
    split
    · omega
    · have := block_lt (e := e) (y := j % (2 * e + 1) - (e + 1)) (by omega) (show j / (2 * e + 1) + 1 < r + 1 by omega); omega
  · intro j hj
    have t := key j hj; have x := hx j
    have b₁ := fun h => block_lt (e := e) (y := j % (2 * e + 1)) h (show j / (2 * e + 1) < r + 1 by omega)
    have b₂ := fun h => block_lt (e := e) (y := j % (2 * e + 1) - 1) h (show j / (2 * e + 1) < r + 1 by omega)
    simp only [repetition]
    rw [Nat.mul_add e (j / (2 * e + 1)) 1]
    split <;> split <;> (try split) <;> (try split) <;> omega
  · intro j _; exact Nat.one_pos

/-- The level of a check is its number, counted from 1. -/
def repetitionLevel (e r a : Nat) : Nat := if a = e * (r + 1) + 1 then 0 else if a = e * (r + 1) then e + 1 else a % e + 1

theorem repetitionLevel_near (e r : Nat) : repetitionLevel e r (e * (r + 1) + 1) = 0 := if_pos rfl

theorem repetitionLevel_far (e r : Nat) : repetitionLevel e r (e * (r + 1)) = e + 1 := by
  rw [repetitionLevel, if_neg (by omega), if_pos rfl]

theorem repetitionLevel_place {e r t y : Nat} (hy : y < e) (ht : t < r + 1) : repetitionLevel e r (e * t + y) = y + 1 := by
  have := block_lt hy ht
  rw [repetitionLevel, if_neg (by omega), if_neg (by omega), block_mod t hy]

/-- **One step forward, two on the level, one back.** -/
def repetitionLevels (e r : Nat) : Leveled (repetition e r) (e + 1) 1 2 1 r where
  level := repetitionLevel e r
  first := (List.range r).map fun t => ((2 * e + 1) * t, if e = 0 then e * (r + 1) else e * t)
  up a := [((2 * e + 1) * (a / e) + (a % e + 1), if a % e + 1 = e then e * (r + 1) else e * (a / e) + (a % e + 1))]
  flat a :=
    (if a / e < r then [((2 * e + 1) * (a / e) + (a % e + (e + 1)), e * (a / e + 1) + a % e)] else []) ++
      if 0 < a / e then [((2 * e + 1) * (a / e - 1) + (a % e + (e + 1)), e * (a / e - 1) + a % e)] else []
  down a := [((2 * e + 1) * (a / e) + a % e, if a % e = 0 then e * (r + 1) + 1 else e * (a / e) + (a % e - 1))]
  far := repetitionLevel_far e r
  near := repetitionLevel_near e r
  first_le := by simp
  up_le _ _ := by simp
  flat_le _ _ := by split <;> split <;> simp
  down_le _ _ := by simp
  first_level := by
    intro x hx
    obtain ⟨t, ht, rfl⟩ := List.mem_map.1 hx
    have ht := List.mem_range.1 ht
    show repetitionLevel e r (if e = 0 then _ else _) = 1
    split
    · subst e; exact repetitionLevel_far 0 r
    · exact repetitionLevel_place (y := 0) (by omega) (by omega)
  up_level := by
    intro a ha x hx
    have ha : a < e * (r + 1) := ha
    have pos : 0 < e := by rcases Nat.eq_zero_or_pos e with rfl | h <;> omega
    have hy := Nat.mod_lt a pos; have ht : a / e < r + 1 := Nat.div_lt_of_lt_mul ha
    have own := repetitionLevel_place (r := r) hy ht
    rw [Nat.div_add_mod] at own
    obtain rfl := List.mem_singleton.1 hx
    show repetitionLevel e r (if _ then _ else _) = repetitionLevel e r a + 1
    split
    · next last => rw [repetitionLevel_far, own, last]
    · rw [repetitionLevel_place (by omega) ht, own]
  flat_level := by
    intro a ha x hx
    have ha : a < e * (r + 1) := ha
    have pos : 0 < e := by rcases Nat.eq_zero_or_pos e with rfl | h <;> omega
    have hy := Nat.mod_lt a pos; have ht : a / e < r + 1 := Nat.div_lt_of_lt_mul ha
    have own := repetitionLevel_place (r := r) hy ht
    rw [Nat.div_add_mod] at own
    show repetitionLevel e r x.2 = repetitionLevel e r a
    rcases List.mem_append.1 hx with h | h <;> split at h <;> simp only [List.mem_singleton, List.not_mem_nil] at h <;>
      subst h <;> rw [repetitionLevel_place hy (by omega), own]
  down_level := by
    intro a ha x hx
    have ha : a < e * (r + 1) := ha
    have pos : 0 < e := by rcases Nat.eq_zero_or_pos e with rfl | h <;> omega
    have hy := Nat.mod_lt a pos; have ht : a / e < r + 1 := Nat.div_lt_of_lt_mul ha
    have own := repetitionLevel_place (r := r) hy ht
    rw [Nat.div_add_mod] at own
    obtain rfl := List.mem_singleton.1 hx
    show repetitionLevel e r (if _ then _ else _) + 1 = repetitionLevel e r a
    split
    · next first => rw [repetitionLevel_near, own, first]
    · rw [repetitionLevel_place (by omega) ht, own]; omega
  first_all := by
    intro j c h
    obtain ⟨hj, h⟩ := Net.joins_iff.1 h
    have hj : j < (2 * e + 1) * r := hj
    have ht : j / (2 * e + 1) < r := Nat.div_lt_of_lt_mul hj
    have hx : j % (2 * e + 1) < 2 * e + 1 := Nat.mod_lt _ (by omega)
    have b₁ := fun h => block_lt (e := e) (y := j % (2 * e + 1)) h (show j / (2 * e + 1) < r + 1 by omega)
    have b₂ := fun h => block_lt (e := e) (y := j % (2 * e + 1) - 1) h (show j / (2 * e + 1) < r + 1 by omega)
    have b₃ := fun h => block_lt (e := e) (y := j % (2 * e + 1) - (e + 1)) h (show j / (2 * e + 1) < r + 1 by omega)
    have b₄ := fun h => block_lt (e := e) (y := j % (2 * e + 1) - (e + 1)) h (show j / (2 * e + 1) + 1 < r + 1 by omega)
    have dm := Nat.div_add_mod j (2 * e + 1)
    refine List.mem_map.2 ⟨j / (2 * e + 1), List.mem_range.2 ht, ?_⟩
    simp only [repetition, Net.near] at h
    have zero : j % (2 * e + 1) = 0 := by
      rcases h with ⟨h, _⟩ | ⟨h, _⟩ <;> revert h <;> split <;> (try split) <;> omega
    rw [zero, Nat.add_zero] at dm
    rw [Prod.mk.injEq]; refine ⟨dm, ?_⟩
    rcases h with ⟨_, h⟩ | ⟨h, _⟩
    · rw [← h, zero]; split <;> split <;> (try split) <;> omega
    · exfalso; revert h; rw [zero]; split <;> (try split) <;> omega
  all := by
    intro a ha j c h
    have ha : a < e * (r + 1) := ha
    have pos : 0 < e := by rcases Nat.eq_zero_or_pos e with rfl | h <;> omega
    obtain ⟨hj, h⟩ := Net.joins_iff.1 h
    have hj : j < (2 * e + 1) * r := hj
    have ht : j / (2 * e + 1) < r := Nat.div_lt_of_lt_mul hj
    have hx : j % (2 * e + 1) < 2 * e + 1 := Nat.mod_lt _ (by omega)
    have dm := Nat.div_add_mod j (2 * e + 1)
    generalize j / (2 * e + 1) = t at *
    generalize j % (2 * e + 1) = x at *
    subst dm
    simp only [repetition, Nat.mul_add_mod, Nat.mod_eq_of_lt hx, Nat.mul_add_div (show 2 * e + 1 > 0 by omega),
      Nat.div_eq_of_lt hx, Nat.add_zero] at h
    simp only [List.mem_append, List.mem_singleton]
    rcases h with ⟨h₁, h₂⟩ | ⟨h₁, h₂⟩
    · -- `a` is the first end
      split at h₁
      · omega
      split at h₁
      · -- a qubit, seen from the check before it: forward
        obtain ⟨y, rfl⟩ : ∃ y, x = y + 1 := ⟨x - 1, by omega⟩
        rw [Nat.add_sub_cancel] at h₁
        subst h₁
        refine .inl (.inl ?_)
        rw [block_mod t (by omega), block_div t (by omega), ← h₂]
        congr 1; split <;> split <;> (try split) <;> omega
      · -- a result, seen from the earlier round
        obtain ⟨y, rfl⟩ : ∃ y, x = y + (e + 1) := ⟨x - (e + 1), by omega⟩
        rw [Nat.add_sub_cancel] at h₁ h₂
        subst h₁
        refine .inl (.inr (.inl ?_))
        rw [block_mod t (by omega), block_div t (by omega), if_pos ht, List.mem_singleton, ← h₂, if_neg (by omega),
          if_neg (by omega)]
    · split at h₁
      · -- a qubit, seen from the check behind it: back
        subst h₁
        refine .inr ?_
        rw [block_mod t (by omega), block_div t (by omega), ← h₂]
        congr 1; split <;> (try split) <;> omega
      split at h₁
      · omega
      · -- a result, seen from the later round
        obtain ⟨y, rfl⟩ : ∃ y, x = y + (e + 1) := ⟨x - (e + 1), by omega⟩
        rw [Nat.add_sub_cancel] at h₁ h₂
        subst h₁
        refine .inl (.inr (.inr ?_))
        rw [block_mod _ (by omega), block_div _ (by omega), if_pos (Nat.succ_pos t), List.mem_singleton, ← h₂,
          if_neg (by omega), if_neg (by omega), Nat.add_sub_cancel]

/-- How likely the flips are for which some smallest set with the same changes flips another value. -/
theorem repetition_bad (d r k : Nat) (hd : 1 ≤ d) (hk : 2 * k ≤ d + 1) {p : Rat} (hp : 0 ≤ p) (small : 100 * p ≤ 1)
    {ps : List Rat} (law : Law ps) (hps : ∀ i, ps.getD i 0 ≤ p) :
    Pr ps ((repetition (d - 1) r).Bad 0) ≤ 3 / 5 * r * (100 * p) ^ k / 3 ^ d := by
  have := every_distance (repetition_ok (d - 1) r) (fun _ _ => rfl) (repetitionLevels (d - 1) r) (μ := 3) (m := 5)
    (p := p) (by decide) (by decide) (by decide) (by grind) hp
    (by rw [show (4 : Rat) * 5 ^ 2 = 100 by grind]; exact small) (k := k) (by omega) law hps
  rw [show (4 : Rat) * 5 ^ 2 = 100 by grind, show d - 1 + 1 = d by omega, Rat.mul_comm (r : Rat)] at this
  exact this

/-- **The repetition code with `d` qubits and `r` rounds**, each qubit and each result flipped with probability at most
`p ≤ 1 / 100`.  A decoder whose answer comes from a smallest set of flips with the same changes gives another value for the
flip of `Z̄` with probability at most `3/5 r (100 p) ^ k / 3 ^ d`, where `2 k ≤ d + 1`. -/
theorem repetition_every_distance (d r k : Nat) (hd : 1 ≤ d) (hk : 2 * k ≤ d + 1) {p : Rat} (hp : 0 ≤ p)
    (small : 100 * p ≤ 1) {ps : List Rat} (law : Law ps) (hps : ∀ i, ps.getD i 0 ≤ p) {D : Choice → Option Bool}
    (promise : (repetition (d - 1) r).Fewest D) :
    Pr ps (fun e => ∃ c, D ((repetition (d - 1) r).changes e) = some c ∧
      c ≠ (repetition (d - 1) r).odd e (repetition (d - 1) r).near) ≤ 3 / 5 * r * (100 * p) ^ k / 3 ^ d :=
  Rat.le_trans (promise.le law) (repetition_bad d r k hd hk hp small law hps)

/-! ## The rotated surface code -/

namespace Rotated
variable (h r : Nat)

/-- The checks `Z` of the code with `d = 2 h + 1`: `h + 1` on each of the levels `1 … 2 h`. -/
abbrev checks : Nat := 2 * h * (h + 1)

/-- The check on level `i` in column `c` in round `t`.  Level and column are both even or both odd. -/
def place (t i c : Nat) : Nat := checks h * t + ((h + 1) * (i - 1) + c / 2)

def roundOf (a : Nat) : Nat := a / checks h
def levelOf (a : Nat) : Nat := a % checks h / (h + 1) + 1
def columnOf (a : Nat) : Nat := 2 * (a % checks h % (h + 1)) + levelOf h a % 2

/-- There is such a check. -/
structure Valid (t i c : Nat) : Prop where
  t_le : t ≤ r
  i_pos : 1 ≤ i
  i_le : i ≤ 2 * h
  c_le : c ≤ 2 * h + 1
  even : (i + c) % 2 = 0

/-- Qubit `(i, j)` lies between the levels `i` and `i + 1`.  It joins these two columns. -/
def start (i j : Nat) : Nat := if (i + j) % 2 = 0 then j else j + 1
def stop (i j : Nat) : Nat := if (i + j) % 2 = 0 then j + 1 else j

/-- What can flip in one round: the qubits and the results. -/
abbrev block : Nat := (2 * h + 1) * (2 * h + 1) + checks h

variable {h r}

theorem inner {t i c : Nat} (v : Valid h r t i c) : (h + 1) * (i - 1) + c / 2 < checks h := by
  have := v.i_pos; have := v.i_le; have := v.c_le; have := v.even
  have := block_lt (e := h + 1) (y := c / 2) (t := i - 1) (r := 2 * h) (by omega) (by omega)
  rwa [Nat.mul_comm (h + 1) (2 * h)] at this

theorem place_lt {t i c : Nat} (v : Valid h r t i c) : place h t i c < checks h * (r + 1) :=
  block_lt (inner v) (Nat.lt_succ_of_le v.t_le)

theorem roundOf_place {t i c : Nat} (v : Valid h r t i c) : roundOf h (place h t i c) = t := block_div t (inner v)

theorem levelOf_place {t i c : Nat} (v : Valid h r t i c) : levelOf h (place h t i c) = i := by
  have := v.i_pos; have := v.c_le; have := v.even; have := v.i_le
  rw [levelOf, place, block_mod t (inner v), block_div _ (by omega)]; omega

theorem columnOf_place {t i c : Nat} (v : Valid h r t i c) : columnOf h (place h t i c) = c := by
  have := v.i_pos; have := v.c_le; have := v.even; have := v.i_le
  rw [columnOf, levelOf_place v, place, block_mod t (inner v), block_mod _ (by omega)]; omega

theorem valid_of {a : Nat} (ha : a < checks h * (r + 1)) : Valid h r (roundOf h a) (levelOf h a) (columnOf h a) := by
  have pos : 0 < checks h := by
    rcases Nat.eq_zero_or_pos (checks h) with e | e
    · rw [e] at ha; omega
    · exact e
  have ht : a / checks h < r + 1 := Nat.div_lt_of_lt_mul ha
  have hz : a % checks h < checks h := Nat.mod_lt _ pos
  have hi : a % checks h / (h + 1) < 2 * h := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm (h + 1)])
  have hy : a % checks h % (h + 1) < h + 1 := Nat.mod_lt _ (by omega)
  constructor <;> simp only [roundOf, columnOf, levelOf] <;> generalize a % checks h / (h + 1) = q at * <;>
    generalize a % checks h % (h + 1) = y at * <;> omega

theorem place_of {a : Nat} : place h (roundOf h a) (levelOf h a) (columnOf h a) = a := by
  rw [place, columnOf, levelOf, roundOf, Nat.add_sub_cancel,
    show (2 * (a % checks h % (h + 1)) + (a % checks h / (h + 1) + 1) % 2) / 2 = a % checks h % (h + 1) by omega,
    Nat.div_add_mod, Nat.div_add_mod]

theorem valid_start {t i j : Nat} (ht : t ≤ r) (hi : 1 ≤ i) (hi' : i ≤ 2 * h) (hj : j < 2 * h + 1) :
    Valid h r t i (start i j) := by
  constructor <;> (try simp only [start]) <;> (try split) <;> omega

theorem valid_stop {t i j : Nat} (ht : t ≤ r) (hi : i + 1 ≤ 2 * h) (hj : j < 2 * h + 1) :
    Valid h r t (i + 1) (stop i j) := by
  constructor <;> (try simp only [stop]) <;> (try split) <;> omega

end Rotated

open Rotated in
/-- The graph of the checks `Z` of the rotated surface code with `d = 2 h + 1` and `r` rounds with errors.  In each round the
first `d²` edges are the qubits `(i, j)`, in the order `d i + j`, and the others the results. -/
def surface (h r : Nat) : Net where
  n := checks h * (r + 1)
  m := block h * r
  u e :=
    if e % block h < (2 * h + 1) * (2 * h + 1) then
      if e % block h / (2 * h + 1) = 0 then checks h * (r + 1) + 1
      else place h (e / block h) (e % block h / (2 * h + 1)) (start (e % block h / (2 * h + 1)) (e % block h % (2 * h + 1)))
    else checks h * (e / block h) + (e % block h - (2 * h + 1) * (2 * h + 1))
  v e :=
    if e % block h < (2 * h + 1) * (2 * h + 1) then
      if e % block h / (2 * h + 1) = 2 * h then checks h * (r + 1)
      else place h (e / block h) (e % block h / (2 * h + 1) + 1) (stop (e % block h / (2 * h + 1)) (e % block h % (2 * h + 1)))
    else checks h * (e / block h + 1) + (e % block h - (2 * h + 1) * (2 * h + 1))
  w _ := 1

namespace Rotated
variable {h r : Nat}

/-- Each edge is a qubit in a round or a result in a round. -/
theorem edge_cases {e : Nat} (he : e < block h * r) :
    (∃ t < r, ∃ i < 2 * h + 1, ∃ j < 2 * h + 1, e = block h * t + ((2 * h + 1) * i + j)) ∨
      ∃ t < r, ∃ z < checks h, e = block h * t + ((2 * h + 1) * (2 * h + 1) + z) := by
  have ht : e / block h < r := Nat.div_lt_of_lt_mul he
  have hx : e % block h < block h := Nat.mod_lt _ (by simp only [block, Nat.mul_add, Nat.add_mul]; omega)
  have dm := Nat.div_add_mod e (block h)
  by_cases q : e % block h < (2 * h + 1) * (2 * h + 1)
  · refine .inl ⟨_, ht, e % block h / (2 * h + 1), Nat.div_lt_of_lt_mul q, e % block h % (2 * h + 1),
      Nat.mod_lt _ (by omega), ?_⟩
    rw [Nat.div_add_mod, dm]
  · refine .inr ⟨_, ht, e % block h - (2 * h + 1) * (2 * h + 1), ?_, ?_⟩
    · simp only [block] at hx q ⊢; omega
    · rw [Nat.add_sub_cancel' (Nat.le_of_not_lt q), dm]

section edges
variable {t i j : Nat}

theorem qubit_lt (hi : i < 2 * h + 1) (hj : j < 2 * h + 1) : (2 * h + 1) * i + j < (2 * h + 1) * (2 * h + 1) := block_lt hj hi

theorem u_qubit (hi : i < 2 * h + 1) (hj : j < 2 * h + 1) : (surface h r).u (block h * t + ((2 * h + 1) * i + j)) =
    if i = 0 then checks h * (r + 1) + 1 else place h t i (start i j) := by
  have q := qubit_lt hi hj
  have q' : (2 * h + 1) * i + j < block h := by simp only [block]; omega
  simp only [surface, block_mod t q', block_div t q', if_pos q, block_div i hj, block_mod i hj]

theorem v_qubit (hi : i < 2 * h + 1) (hj : j < 2 * h + 1) : (surface h r).v (block h * t + ((2 * h + 1) * i + j)) =
    if i = 2 * h then checks h * (r + 1) else place h t (i + 1) (stop i j) := by
  have q := qubit_lt hi hj
  have q' : (2 * h + 1) * i + j < block h := by simp only [block]; omega
  simp only [surface, block_mod t q', block_div t q', if_pos q, block_div i hj, block_mod i hj]

variable {z : Nat}

theorem u_result (hz : z < checks h) :
    (surface h r).u (block h * t + ((2 * h + 1) * (2 * h + 1) + z)) = checks h * t + z := by
  have q' : (2 * h + 1) * (2 * h + 1) + z < block h := by simp only [block]; omega
  simp only [surface, block_mod t q', block_div t q', if_neg (Nat.not_lt.2 (Nat.le_add_right _ z)), Nat.add_sub_cancel_left]

theorem v_result (hz : z < checks h) :
    (surface h r).v (block h * t + ((2 * h + 1) * (2 * h + 1) + z)) = checks h * (t + 1) + z := by
  have q' : (2 * h + 1) * (2 * h + 1) + z < block h := by simp only [block]; omega
  simp only [surface, block_mod t q', block_div t q', if_neg (Nat.not_lt.2 (Nat.le_add_right _ z)), Nat.add_sub_cancel_left]

end edges

/-- The level of a place. -/
def level (h r a : Nat) : Nat :=
  if a = checks h * (r + 1) + 1 then 0 else if a = checks h * (r + 1) then 2 * h + 1 else levelOf h a

theorem level_near : level h r (checks h * (r + 1) + 1) = 0 := if_pos rfl

theorem level_far : level h r (checks h * (r + 1)) = 2 * h + 1 := by
  rw [level, if_neg (by omega), if_pos rfl]

theorem level_of {a : Nat} (ha : a < checks h * (r + 1)) : level h r a = levelOf h a := by
  rw [level, if_neg (by omega), if_neg (by omega)]

theorem level_place {t i c : Nat} (v : Valid h r t i c) : level h r (place h t i c) = i := by
  rw [level_of (place_lt v), levelOf_place v]

end Rotated

open Rotated

theorem surface_ok (h r : Nat) : (surface h r).Ok := by
  have near : (surface h r).near = checks h * (r + 1) + 1 := rfl
  constructor
  · intro e he
    rw [near]
    rcases edge_cases he with ⟨t, ht, i, hi, j, hj, rfl⟩ | ⟨t, ht, z, hz, rfl⟩
    · rw [u_qubit hi hj]; split
      · omega
      · have := place_lt (valid_start (r := r) (h := h) (t := t) (i := i) (j := j) (by omega) (by omega) (by omega) hj); omega
    · rw [u_result hz]; have := block_lt hz (show t < r + 1 by omega); omega
  · intro e he
    rw [near]
    rcases edge_cases he with ⟨t, ht, i, hi, j, hj, rfl⟩ | ⟨t, ht, z, hz, rfl⟩
    · rw [v_qubit hi hj]; split
      · omega
      · have := place_lt (valid_stop (r := r) (h := h) (t := t) (i := i) (j := j) (by omega) (by omega) hj); omega
    · rw [v_result hz]; have := block_lt hz (show t + 1 < r + 1 by omega); omega
  · intro e he same
    have eq := congrArg (level h r) same
    rcases edge_cases he with ⟨t, ht, i, hi, j, hj, rfl⟩ | ⟨t, ht, z, hz, rfl⟩
    · have lu : level h r ((surface h r).u (block h * t + ((2 * h + 1) * i + j))) = i := by
        rw [u_qubit hi hj]; split
        · next zero => rw [level_near, zero]
        · exact level_place (valid_start (by omega) (by omega) (by omega) hj)
      have lv : level h r ((surface h r).v (block h * t + ((2 * h + 1) * i + j))) = i + 1 := by
        rw [v_qubit hi hj]; split
        · next last => rw [level_far, last]
        · exact level_place (valid_stop (by omega) (by omega) hj)
      omega
    · rw [u_result hz, v_result hz, Nat.mul_add] at same; omega
  · intro e _; exact Nat.one_pos

theorem two_le {α : Type} {p q : Prop} [Decidable p] [Decidable q] (x y : α) :
    ((if p then [x] else []) ++ if q then [y] else []).length ≤ 2 := by
  split <;> split <;> simp

/-- **Two steps forward, two on the level, two back.** -/
def surfaceLevels (h r : Nat) : Leveled (surface h r) (2 * h + 1) 2 2 2 (r * (2 * h + 1)) where
  level := level h r
  first := (List.range (r * (2 * h + 1))).map fun k =>
    (block h * (k / (2 * h + 1)) + ((2 * h + 1) * 0 + k % (2 * h + 1)),
      if 0 = 2 * h then checks h * (r + 1) else place h (k / (2 * h + 1)) (0 + 1) (stop 0 (k % (2 * h + 1))))
  up a :=
    let t := roundOf h a; let i := levelOf h a; let c := columnOf h a
    let to := fun j => if i = 2 * h then checks h * (r + 1) else place h t (i + 1) (stop i j)
    (if c < 2 * h + 1 then [(block h * t + ((2 * h + 1) * i + c), to c)] else []) ++
      if 0 < c then [(block h * t + ((2 * h + 1) * i + (c - 1)), to (c - 1))] else []
  flat a :=
    let t := roundOf h a; let z := a % checks h
    (if t < r then [(block h * t + ((2 * h + 1) * (2 * h + 1) + z), checks h * (t + 1) + z)] else []) ++
      if 0 < t then [(block h * (t - 1) + ((2 * h + 1) * (2 * h + 1) + z), checks h * (t - 1) + z)] else []
  down a :=
    let t := roundOf h a; let i := levelOf h a - 1; let c := columnOf h a
    let to := fun j => if i = 0 then checks h * (r + 1) + 1 else place h t i (start i j)
    (if c < 2 * h + 1 then [(block h * t + ((2 * h + 1) * i + c), to c)] else []) ++
      if 0 < c then [(block h * t + ((2 * h + 1) * i + (c - 1)), to (c - 1))] else []
  far := level_far
  near := level_near
  first_le := by simp
  up_le _ _ := two_le _ _
  flat_le _ _ := two_le _ _
  down_le _ _ := two_le _ _
  first_level := by
    intro x hx
    obtain ⟨k, hk, rfl⟩ := List.mem_map.1 hx
    have hk : k / (2 * h + 1) < r := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact List.mem_range.1 hk)
    have hj : k % (2 * h + 1) < 2 * h + 1 := Nat.mod_lt _ (by omega)
    show level h r (if _ then _ else _) = 1
    split
    · next zero => rw [level_far]; omega
    · exact level_place (valid_stop (by omega) (by omega) hj)
  up_level := by
    intro a ha x hx
    have v := valid_of (h := h) (r := r) (a := a) ha
    have one := v.i_pos; have two := v.i_le; have three := v.c_le; have four := v.t_le
    show level h r x.2 = level h r a + 1
    rw [level_of ha]
    rcases List.mem_append.1 hx with hx | hx <;> split at hx <;> simp only [List.mem_singleton, List.not_mem_nil] at hx <;>
      subst hx <;> simp only <;> split
    · next last => rw [level_far, last]
    · exact level_place (valid_stop four (by omega) (by omega))
    · next last => rw [level_far, last]
    · exact level_place (valid_stop four (by omega) (by omega))
  flat_level := by
    intro a ha x hx
    have v := valid_of (h := h) (r := r) (a := a) ha
    have four := v.t_le
    have pos : 0 < checks h := by
      rcases Nat.eq_zero_or_pos (checks h) with e | e
      · have ha : a < checks h * (r + 1) := ha
        rw [e] at ha; omega
      · exact e
    have hz : a % checks h < checks h := Nat.mod_lt _ pos
    show level h r x.2 = level h r a
    rw [level_of ha]
    have same : ∀ t < r + 1, level h r (checks h * t + a % checks h) = levelOf h a := fun t ht => by
      rw [level_of (block_lt hz ht), levelOf, block_mod t hz, levelOf]
    rcases List.mem_append.1 hx with hx | hx <;> split at hx <;> simp only [List.mem_singleton, List.not_mem_nil] at hx <;>
      subst hx <;> exact same _ (by omega)
  down_level := by
    intro a ha x hx
    have v := valid_of (h := h) (r := r) (a := a) ha
    have one := v.i_pos; have two := v.i_le; have three := v.c_le; have four := v.t_le
    show level h r x.2 + 1 = level h r a
    rw [level_of ha]
    rcases List.mem_append.1 hx with hx | hx <;> split at hx <;> simp only [List.mem_singleton, List.not_mem_nil] at hx <;>
      subst hx <;> simp only <;> split
    · rw [level_near]; omega
    · rw [level_place (valid_start four (by omega) (by omega) (by omega))]; omega
    · rw [level_near]; omega
    · rw [level_place (valid_start four (by omega) (by omega) (by omega))]; omega
  first_all := by
    intro e c he
    obtain ⟨lt, he⟩ := Net.joins_iff.1 he
    change _ = checks h * (r + 1) + 1 ∧ _ ∨ _ = checks h * (r + 1) + 1 ∧ _ at he
    rcases edge_cases lt with ⟨t, ht, i, hi, j, hj, rfl⟩ | ⟨t, ht, z, hz, rfl⟩
    · rw [u_qubit hi hj, v_qubit hi hj] at he
      have no : ¬(if i = 2 * h then checks h * (r + 1) else place h t (i + 1) (stop i j)) = checks h * (r + 1) + 1 := by
        split
        · omega
        · have := place_lt (valid_stop (r := r) (h := h) (t := t) (i := i) (j := j) (by omega) (by omega) hj); omega
      obtain ⟨hu, hv⟩ := he.resolve_right fun x => no x.1
      obtain rfl : i = 0 := by
        apply Classical.byContradiction; intro ne
        rw [if_neg ne] at hu
        have := place_lt (valid_start (r := r) (h := h) (t := t) (i := i) (j := j) (by omega) (by omega) (by omega) hj); omega
      refine List.mem_map.2 ⟨(2 * h + 1) * t + j, List.mem_range.2 (by rw [Nat.mul_comm r]; exact block_lt hj ht), ?_⟩
      rw [block_div t hj, block_mod t hj, hv]
    · rw [u_result hz, v_result hz] at he
      have := block_lt hz (show t < r + 1 by omega); have := block_lt hz (show t + 1 < r + 1 by omega)
      omega
  all := by
    intro a ha e c he
    have ha : a < checks h * (r + 1) := ha
    obtain ⟨lt, he⟩ := Net.joins_iff.1 he
    simp only [List.mem_append]
    rcases edge_cases lt with ⟨t, ht, i, hi, j, hj, rfl⟩ | ⟨t, ht, z, hz, rfl⟩
    · rw [u_qubit hi hj, v_qubit hi hj] at he
      rcases he with ⟨hu, hv⟩ | ⟨hv, hu⟩
      · -- a qubit, seen from the check before it: forward
        split at hu
        · omega
        have v := valid_start (r := r) (h := h) (t := t) (i := i) (j := j) (by omega) (by omega) (by omega) hj
        subst hu; subst hv
        refine .inl (.inl ?_)
        rw [roundOf_place v, levelOf_place v, columnOf_place v]
        simp only [start]
        split
        · exact .inl (by simp)
        · exact .inr (by simp)
      · -- a qubit, seen from the check behind it: back
        split at hv
        · omega
        have v := valid_stop (r := r) (h := h) (t := t) (i := i) (j := j) (by omega) (by omega) hj
        subst hu; subst hv
        refine .inr ?_
        rw [roundOf_place v, levelOf_place v, columnOf_place v]
        simp only [stop, Nat.add_sub_cancel]
        split
        · exact .inr (by simp)
        · exact .inl (by simp)
    · rw [u_result hz, v_result hz] at he
      rcases he with ⟨hu, hv⟩ | ⟨hv, hu⟩
      · subst hu; subst hv
        refine .inl (.inr (.inl ?_))
        simp only [roundOf, block_div t hz, block_mod t hz, if_pos ht, List.mem_singleton]
      · subst hu; subst hv
        refine .inl (.inr (.inr ?_))
        simp only [roundOf, block_div (t + 1) hz, block_mod (t + 1) hz, if_pos (Nat.succ_pos t), List.mem_singleton,
          Nat.add_sub_cancel]

/-- How likely the flips are for which some smallest set with the same changes flips another value. -/
theorem surface_bad (d r k : Nat) (odd : d % 2 = 1) (hk : 2 * k ≤ d + 1) {p : Rat} (hp : 0 ≤ p) (small : 169 * p ≤ 1)
    {ps : List Rat} (law : Law ps) (hps : ∀ i, ps.getD i 0 ≤ p) :
    Pr ps ((surface (d / 2) r).Bad 0) ≤ 4 / 13 * r * d * (169 * p) ^ k / 2 ^ d := by
  have := every_distance (surface_ok (d / 2) r) (fun _ _ => rfl) (surfaceLevels (d / 2) r) (μ := 2) (m := 13 / 2)
    (p := p) (by decide) (by decide) (by decide) (by grind) hp
    (by rw [show (4 : Rat) * (13 / 2) ^ 2 = 169 by grind]; exact small) (k := k) (by omega) law hps
  rw [show (4 : Rat) * (13 / 2) ^ 2 = 169 by grind, show 2 * (d / 2) + 1 = d by omega, Rat.natCast_mul] at this
  rwa [show (r : Rat) * d * (2 / (13 / 2)) = 4 / 13 * r * d by grind] at this

/-- **The rotated surface code with odd `d` and `r` rounds**, each data qubit flipped by `X` before each round and each
result of a check `Z` flipped, with probability at most `p ≤ 1 / 169`.  A decoder whose answer comes from a smallest set of
flips with the same changes gives another value for the flip of `Z̄` with probability at most
`4/13 r d (169 p) ^ k / 2 ^ d`, where `2 k ≤ d + 1`. -/
theorem surface_every_distance (d r k : Nat) (odd : d % 2 = 1) (hk : 2 * k ≤ d + 1) {p : Rat} (hp : 0 ≤ p)
    (small : 169 * p ≤ 1) {ps : List Rat} (law : Law ps) (hps : ∀ i, ps.getD i 0 ≤ p) {D : Choice → Option Bool}
    (promise : (surface (d / 2) r).Fewest D) :
    Pr ps (fun e => ∃ c, D ((surface (d / 2) r).changes e) = some c ∧
      c ≠ (surface (d / 2) r).odd e (surface (d / 2) r).near) ≤ 4 / 13 * r * d * (169 * p) ^ k / 2 ^ d :=
  Rat.le_trans (promise.le law) (surface_bad d r k odd hk hp small law hps)

end LerProof
