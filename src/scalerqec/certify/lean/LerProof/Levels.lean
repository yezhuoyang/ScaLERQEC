import LerProof.Grid
/-!
# The ranks of the arcs, and the points of a sequence

The rank of an arc is the sum of the levels of its ends, so a sequence of arcs goes forward.  Without the keys the score of a sequence
is a number of points.  `Grid.Ok.between` says that a rival of a window with enough points stays between the levels of its ends.
-/
namespace LerProof
open DecoderProof

theorem add_le_add {a b c d : Rat} (h : a ≤ b) (h' : c ≤ d) : a + c ≤ b + d := by grind

/-- The items have different images in a list, or their terms are zero. -/
theorem rsum_image {α β : Type} [DecidableEq β] (g : α → β) {l : List α} {m : List β} {f : β → Rat} (nonneg : ∀ b, 0 ≤ f b)
    (nodup : (l.map g).Nodup) (sub : ∀ a ∈ l, f (g a) = 0 ∨ g a ∈ m) : rsum l (fun a => f (g a)) ≤ rsum m f := by
  induction l generalizing m with
  | nil => exact rsum_nonneg fun b _ => nonneg b
  | cons a l ih =>
    obtain ⟨new, nodup⟩ := List.nodup_cons.1 nodup
    rw [rsum_cons]
    rcases sub a (by simp) with z | h
    · have := ih nodup fun b hb => sub b (by simp [hb])
      rw [z, Rat.zero_add]; exact this
    · have key : rsum m f = f (g a) + rsum (m.erase (g a)) f := by
        clear ih sub
        induction m with
        | nil => simp at h
        | cons b m ih =>
          by_cases e : b = g a
          · subst e; simp
          · have h : g a ∈ m := by simpa [Ne.symm e] using h
            rw [List.erase_cons_tail (by simpa using e), rsum_cons, rsum_cons, ih h]; grind
      rw [key]
      have := ih (m := m.erase (g a)) nodup fun b hb => (sub b (by simp [hb])).imp_right fun h =>
        (List.mem_erase_of_ne fun e => new (by rw [← e]; exact List.mem_map_of_mem hb)).2 h
      grind

/-- A sum over fewer items. -/
theorem rsum_filter_mono {α : Type} {l : List α} {p q : α → Bool} {f : α → Rat} (nonneg : ∀ a ∈ l, 0 ≤ f a)
    (h : ∀ a ∈ l, p a = true → q a = true) : rsum (l.filter p) f ≤ rsum (l.filter q) f := by
  induction l with
  | nil => exact Rat.le_refl
  | cons a l ih =>
    have := ih (fun b hb => nonneg b (by simp [hb])) fun b hb => h b (by simp [hb])
    have := nonneg a (by simp)
    have := h a (by simp)
    simp only [List.filter_cons]
    split
    · rename_i pa; rw [if_pos (this pa)]; simp only [rsum_cons]; grind
    · split
      · rw [rsum_cons]; grind
      · assumption

namespace Grid

/-- The rule without the keys and in points. -/
def plain (𝓖 : Grid) : Rule where
  near := 𝓖.near
  far := 𝓖.far
  arcs := 𝓖.arcs
  rank a := 𝓖.level a.tail + 𝓖.level a.head
  gain a := if 𝓖.rises a then 8 else 1
  loss x y := 6 * 𝓖.need x y

variable {𝓖 : Grid}

/-- The rank of an arc: twice the level of a sideways one, and one more for an arc up. -/
def rank (𝓖 : Grid) (a : Arc) : Nat := 𝓖.level a.tail + 𝓖.level a.head

theorem Ok.level_le_top (ok : 𝓖.Ok) {x : Nat} (hx : x ≤ 𝓖.near) : 𝓖.level x ≤ 𝓖.top := by
  rw [Grid.level]
  split
  · exact Nat.zero_le _
  · split
    · exact Nat.le_refl _
    · have := ok.level x (by simp only [near, far] at *; omega); omega

/-- The levels and the rank of an arc. -/
theorem Ok.ranks (ok : 𝓖.Ok) {a : Arc} (h : a ∈ 𝓖.arcs) :
    (𝓖.rank a % 2 = 1 ∧ 𝓖.rises a = true ∧ 𝓖.level a.head = 𝓖.level a.tail + 1) ∨
      (𝓖.rank a % 2 = 0 ∧ 𝓖.rises a = false ∧ 𝓖.level a.head = 𝓖.level a.tail) := by
  rcases ok.levels h with ⟨r, l⟩ | ⟨r, l⟩
  · left; exact ⟨by rw [rank, l]; omega, r, l⟩
  · right; exact ⟨by rw [rank, l]; omega, r, l⟩

/-- An arc that is not the first or the last one of a way. -/
theorem Ok.tail_inner (ok : 𝓖.Ok) {a : Arc} (h : a ∈ 𝓖.arcs) (r : 2 ≤ 𝓖.rank a) : a.tail < 𝓖.n := by
  rcases (ok.arc h).1 with ⟨t, h, l⟩ | ⟨t, h, l⟩ | ⟨t, h, s⟩ | ⟨t, h, s, _⟩
  · rw [rank, t, level_near, level_inner h, l] at r; omega
  all_goals exact t

theorem Ok.head_inner (ok : 𝓖.Ok) {a : Arc} (h : a ∈ 𝓖.arcs) (r : 𝓖.rank a + 1 < 2 * 𝓖.top) : a.head < 𝓖.n := by
  rcases (ok.arc h).1 with ⟨t, h, l⟩ | ⟨t, h, l⟩ | ⟨t, h, s⟩ | ⟨t, h, s, _⟩
  · exact h
  · rw [rank, h, level_far, level_inner t] at r; omega
  all_goals exact h

/-- The rivals of a window whose arcs have ranks between those of its ends. -/
def Between (𝓖 : Grid) (h z : Nat) (b : Int) (k : Nat) (G : List Arc) : Prop :=
  𝓖.plain.Seq G ∧ (∀ g ∈ G, 2 * 𝓖.level h ≤ 𝓖.rank g ∧ 𝓖.rank g ≤ 2 * 𝓖.level z) ∧ b ≤ 𝓖.plain.span h G z ∧ k ≤ G.length

/-! ## Rivals go forward -/

theorem Ok.need_level (ok : 𝓖.Ok) {x y : Nat} (hx : x ≤ 𝓖.near) (hy : y ≤ 𝓖.near) (h : 𝓖.need x y < 1000000) :
    𝓖.level x ≤ 𝓖.level y := by
  rw [need] at h
  split at h
  · rename_i e
    rcases e with rfl | rfl
    · rw [level_near]; exact Nat.zero_le _
    · rw [level_far]; exact ok.level_le_top hx
  · rename_i e
    split at h
    · omega
    · rename_i e'
      have hx : x < 𝓖.n := by simp only [near, far] at *; omega
      have hy : y < 𝓖.n := by simp only [near, far] at *; omega
      rw [level_inner hx, level_inner hy]
      exact Pos.level_le h

theorem Ok.ends_le (ok : 𝓖.Ok) {a : Arc} (h : a ∈ 𝓖.arcs) : a.tail ≤ 𝓖.near ∧ a.head ≤ 𝓖.near := by
  rcases (ok.arc h).1 with ⟨t, h, _⟩ | ⟨t, h, _⟩ | ⟨t, h, _⟩ | ⟨t, h, _, _⟩ <;> simp only [near, far] at * <;> omega

theorem plain_gain (a : Arc) : 𝓖.plain.gain a = if 𝓖.rises a then 8 else 1 := rfl
theorem plain_loss (x y : Nat) : 𝓖.plain.loss x y = 6 * 𝓖.need x y := rfl

/-- A sequence with enough points goes forward. -/
theorem Ok.forward (ok : 𝓖.Ok) {G : List Arc} (mem : ∀ g ∈ G, g ∈ 𝓖.arcs) {h z : Nat} (hh : h ≤ 𝓖.near) (hz : z ≤ 𝓖.near) {b : Int}
    (low : 8 * (G.length : Int) - 6000000 < b) (le : b ≤ 𝓖.plain.span h G z) :
    𝓖.level h ≤ 𝓖.level z ∧ ∀ g ∈ G, 𝓖.level h ≤ 𝓖.level g.tail ∧ 𝓖.level g.head ≤ 𝓖.level z := by
  have most : ∀ (G : List Arc) (h : Nat), 𝓖.plain.span h G z ≤ 8 * (G.length : Int) := by
    intro G
    induction G with
    | nil => intro h; rw [Rule.span, plain_loss]; simp only [List.length_nil]; omega
    | cons g G ih =>
      intro h
      have := ih g.head
      rw [Rule.span, plain_loss, plain_gain, List.length_cons]
      split <;> omega
  induction G generalizing h b with
  | nil =>
    rw [Rule.span, plain_loss] at le
    simp only [List.length_nil] at low
    exact ⟨ok.need_level hh hz (by omega), by simp⟩
  | cons g G ih =>
    have hg := mem g (by simp)
    have ends := ok.ends_le hg
    have up := ok.levels hg
    have rest := most G g.head
    rw [Rule.span, plain_loss, plain_gain] at le
    rw [List.length_cons] at low
    have g8 : (if 𝓖.rises g then (8 : Int) else 1) ≤ 8 := by split <;> omega
    generalize (if 𝓖.rises g then (8 : Int) else 1) = c at *
    have first := ok.need_level hh ends.1 (by omega)
    obtain ⟨all, inner⟩ := ih (fun a ha => mem a (by simp [ha])) ends.2 (b := b - c + 6 * 𝓖.need h g.tail) (by omega) (by omega)
    refine ⟨by omega, fun a ha => ?_⟩
    rcases List.mem_cons.1 ha with rfl | ha
    · exact ⟨first, all⟩
    · have := inner a ha; exact ⟨by omega, this.2⟩

/-- **A rival with enough points is one of those that the limits count.** -/
theorem Ok.between (ok : 𝓖.Ok) {G : List Arc} (s : 𝓖.plain.Seq G) {h z : Nat} (hh : h ≤ 𝓖.near) (hz : z ≤ 𝓖.near) {b : Int} {k : Nat}
    (low : 16 * (𝓖.top : Int) - 6000000 < b) (le : b ≤ 𝓖.plain.span h G z) (len : k ≤ G.length) : 𝓖.Between h z b k G := by
  have short : G.length ≤ 2 * 𝓖.top := ok.length_le (G := G) s
  have key := (ok.forward s.1 hh hz (by omega) le).2
  refine ⟨s, fun g hg => ?_, le, len⟩
  have := key g hg
  have := ok.levels (s.1 g hg)
  rw [rank]; omega

/-! ## Points and scores -/

/-- The keys of the arcs up. -/
def keys (𝓖 : Grid) (G : List Arc) : Nat := (G.map fun g => if 𝓖.rises g then 𝓖.key g.edge else 0).sum

theorem span_plain (h : Nat) (G : List Arc) (z : Nat) : 𝓖.rule.span h G z = unit * 𝓖.plain.span h G z + 𝓖.keys G := by
  induction G generalizing h with
  | nil => simp only [Rule.span, keys, rule, plain, List.map_nil, List.sum_nil, Int.natCast_zero, Int.add_zero]; grind
  | cons g G ih =>
    simp only [Rule.span, ih, keys, List.map_cons, List.sum_cons, Int.natCast_add]
    simp only [rule, plain]
    split <;> grind

theorem Ok.keys_lt (ok : 𝓖.Ok) {G : List Arc} (s : 𝓖.rule.Seq G) : (𝓖.keys G : Int) < unit := by
  have short := ok.length_le s
  have each : ∀ G : List Arc, (𝓖.keys G : Int) * (2 * 𝓖.top + 2) ≤ G.length * unit := by
    intro G
    induction G with
    | nil => simp [keys]
    | cons g G ih =>
      have k := ok.key g.edge
      have u : (0 : Int) < unit := by decide
      have e : 𝓖.keys (g :: G) = (if 𝓖.rises g then 𝓖.key g.edge else 0) + 𝓖.keys G := by simp [keys]
      rw [e, List.length_cons]
      push_cast
      rw [Int.add_mul, Int.add_mul, Int.one_mul]
      have : ((if 𝓖.rises g then 𝓖.key g.edge else 0 : Nat) : Int) * (2 * 𝓖.top + 2) ≤ unit := by
        split
        · omega
        · simp only [Int.natCast_zero, Int.zero_mul]; omega
      push_cast at this
      omega
  have := each G
  have u : (0 : Int) < unit := by decide
  have : (G.length : Int) * unit ≤ (2 * 𝓖.top) * unit := Int.mul_le_mul_of_nonneg_right (by omega) (by omega)
  have key : (𝓖.keys G : Int) * (2 * 𝓖.top + 2) < unit * (2 * 𝓖.top + 2) := by
    rw [Int.mul_comm unit, Int.add_mul]; omega
  exact Int.lt_of_mul_lt_mul_right key (by omega)

/-- A sequence that is as good as `b` points has `b` points: the keys are too small to stand for one. -/
theorem Ok.points (ok : 𝓖.Ok) {G : List Arc} (s : 𝓖.rule.Seq G) {h z : Nat} {b : Int} (le : unit * b ≤ 𝓖.rule.span h G z) :
    b ≤ 𝓖.plain.span h G z := by
  have := ok.keys_lt s
  rw [span_plain] at le
  have u : (0 : Int) < unit := by decide
  have : unit * b < unit * (𝓖.plain.span h G z + 1) := by rw [Int.mul_add, Int.mul_one]; omega
  have := Int.lt_of_mul_lt_mul_left this (by omega)
  omega

end Grid
end LerProof
