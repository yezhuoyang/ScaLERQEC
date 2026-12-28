import LerProof.Eval
/-!
# Functions as big numbers

`Packs w n x f` says that the lanes `0 … n-1` of `x` are the values of `f` and that nothing is above them.  Each theorem here is one
operation of the kernel on all values at once.
-/
namespace LerProof
open DecoderProof

/-- The lanes of `x` are the values of `f`. -/
def Packs (w n x : Nat) (f : Nat → Nat) : Prop := ∀ j, lane w x j = if j < n then f j else 0

namespace Packs
variable {w n x y : Nat} {f g : Nat → Nat}

theorem lt (h : Packs w n x f) {j : Nat} (hj : j < n) : f j < 2 ^ w := by
  have := lane_lt w x j
  rwa [h j, if_pos hj] at this

theorem congr (h : Packs w n x f) (e : ∀ j < n, f j = g j) : Packs w n x g := fun j => by
  rw [h j]; split
  · exact e j ‹_›
  · rfl

theorem const {c : Nat} (h : c < 2 ^ w) : Packs w n (fill w c n) fun _ => c := lane_fill h n

theorem zero : Packs w n 0 fun _ => 0 := fun j => by simp [lane]

theorem add (hx : Packs w n x f) (hy : Packs w n y g) (h : ∀ j < n, f j + g j < 2 ^ w) : Packs w n (x + y) fun j => f j + g j := fun j => by
  rw [lane_add fun i => ?_, hx j, hy j]
  · split <;> rfl
  · rw [hx i, hy i]; split
    · exact h i ‹_›
    · exact Nat.two_pow_pos w

theorem mul {c : Nat} (hx : Packs w n x f) (h : ∀ j < n, c * f j < 2 ^ w) : Packs w n (c * x) fun j => c * f j := fun j => by
  rw [lane_mul fun i => ?_, hx j]
  · split <;> rfl
  · rw [hx i]; split
    · exact h i ‹_›
    · exact Nat.two_pow_pos w

theorem sub (hx : Packs w n x f) (hy : Packs w n y g) (h : ∀ j < n, g j ≤ f j) : Packs w n (x - y) fun j => f j - g j := fun j => by
  rw [lane_sub fun i => ?_, hx j, hy j]
  · split <;> rfl
  · rw [hx i, hy i]; split
    · exact h i ‹_›
    · exact Nat.le_refl _

theorem or (hx : Packs w n x f) (hy : Packs w n y g) : Packs w n (x ||| y) fun j => f j ||| g j := fun j => by
  rw [lane_or, hx j, hy j]; split <;> rfl

/-- One where `x ≤ y`. -/
theorem cmp (hw : 0 < w) (hx : Packs w n x f) (hy : Packs w n y g) (lx : ∀ j < n, f j < 2 ^ (w - 1)) (ly : ∀ j < n, g j < 2 ^ (w - 1)) :
    Packs w n (lanesCmp w n (fill w (2 ^ (w - 1)) n) x y) fun j => if f j ≤ g j then 1 else 0 := fun j => by
  have low {z : Nat} {h : Nat → Nat} (hz : Packs w n z h) (lz : ∀ j < n, h j < 2 ^ (w - 1)) (i : Nat) : lane w z i < 2 ^ (w - 1) := by
    rw [hz i]; split
    · exact lz i ‹_›
    · exact Nat.two_pow_pos _
  rw [lanesCmp_sound hw (low hx lx) (fun i hi => by rw [hx i, if_neg (by omega)]) (low hy ly), hx j, hy j]
  by_cases hj : j < n
  · simp [hj]
  · simp [hj]

private theorem and_mask {v c : Nat} (hv : v < 2 ^ w) (hc : c ≤ 1) : v &&& c * (2 ^ w - 1) = if c = 1 then v else 0 := by
  rcases Nat.le_one_iff_eq_zero_or_eq_one.1 hc with rfl | rfl
  · simp
  · rw [Nat.one_mul, Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt hv]; rfl

/-- The lanes of `x` where `y` is one. -/
theorem keep (hx : Packs w n x f) (hy : Packs w n y g) (one : ∀ j < n, g j ≤ 1) :
    Packs w n (x &&& (2 ^ w - 1) * y) fun j => if g j = 1 then f j else 0 := fun j => by
  have full := hy.mul (c := 2 ^ w - 1) fun i hi => by
    have := Nat.mul_le_mul_left (2 ^ w - 1) (one i hi)
    have := Nat.two_pow_pos w; omega
  rw [lane_and, hx j, full j]
  split
  · show f j &&& (2 ^ w - 1) * g j = if g j = 1 then f j else 0
    rw [Nat.mul_comm]; exact and_mask (hx.lt ‹_›) (one j ‹_›)
  · rfl

/-- The smaller one of two values, from the lanes `c` where the first one is not larger. -/
theorem least (hw : 0 < w) (hx : Packs w n x f) (hy : Packs w n y g) (lx : ∀ j < n, f j < 2 ^ (w - 1)) (ly : ∀ j < n, g j < 2 ^ (w - 1)) :
    let c := lanesCmp w n (fill w (2 ^ (w - 1)) n) x y
    Packs w n ((x &&& (2 ^ w - 1) * c) + (y &&& (2 ^ w - 1) * (fill w 1 n - c))) fun j => min (f j) (g j) := by
  intro c
  have hc : Packs w n c _ := cmp hw hx hy lx ly
  have one : ∀ j < n, (if f j ≤ g j then 1 else 0) ≤ 1 := fun j _ => by split <;> omega
  have w1 : 1 < 2 ^ w := Nat.one_lt_two_pow (by omega)
  have a := keep hx hc one
  have hc' : Packs w n (fill w 1 n - c) _ := sub (const w1) hc one
  have b := keep hy hc' fun j _ => Nat.sub_le _ _
  refine (add a b fun j hj => ?_).congr fun j hj => ?_
  · have := hx.lt hj; have := hy.lt hj
    by_cases h : f j ≤ g j <;> simp [h] <;> assumption
  · by_cases h : f j ≤ g j
    · simp [h, Nat.min_eq_left h]
    · simp [h, Nat.min_eq_right (Nat.le_of_not_le h)]

/-- A number is the sum of its lanes. -/
theorem eq_tot (hw : 0 < w) (h : Packs w n x f) : x = tot n fun i => f i * 2 ^ (w * i) := by
  refine lane_ext hw fun j => ?_
  have single (i : Nat) (hi : i < n) (j : Nat) : lane w (f i * 2 ^ (w * i)) j = if j = i then f i else 0 := by
    rw [← Nat.shiftLeft_eq]; exact lane_single (h.lt hi) i j
  have pick (j : Nat) : ∀ m ≤ n, tot m (fun i => lane w (f i * 2 ^ (w * i)) j) = if j < m then f j else 0 := by
    intro m hm
    induction m with
    | zero => rfl
    | succ m ih =>
      rw [tot, ih (by omega), single m (by omega)]
      rcases Nat.lt_trichotomy j m with h | h | h
      · rw [if_neg (by omega), if_pos h, if_pos (by omega), Nat.zero_add]
      · rw [if_pos h, if_neg (by omega), if_pos (by omega), h]; rfl
      · rw [if_neg (by omega), if_neg (by omega), if_neg (by omega)]
  rw [h j, lane_tot fun i => ?_, pick j n (Nat.le_refl n)]
  rw [pick i n (Nat.le_refl n)]; split
  · exact h.lt ‹_›
  · exact Nat.two_pow_pos w

/-- The sum of all lanes. -/
theorem sum (hw : 0 < w) (h : Packs w n x f) (small : tot n f < 2 ^ w - 1) : x % (2 ^ w - 1) = tot n f := by
  have key : ∀ m, (tot m fun i => f i * 2 ^ (w * i)) % (2 ^ w - 1) = tot m f % (2 ^ w - 1) := fun m => by
    induction m with
    | zero => rfl
    | succ m ih =>
      have p : 2 ^ (w * m) % (2 ^ w - 1) = 1 % (2 ^ w - 1) := by
        rw [Nat.pow_mul]
        have := Nat.two_pow_pos w
        rw [show 2 ^ w = (2 ^ w - 1) + 1 by omega, Nat.pow_mod, Nat.add_sub_cancel, Nat.add_mod_left, ← Nat.pow_mod, Nat.one_pow]
      rw [tot, tot, Nat.add_mod, ih, Nat.mul_mod, p, ← Nat.mul_mod, Nat.mul_one, ← Nat.add_mod]
  rw [eq_tot hw h, key, Nat.mod_eq_of_lt small]

/-- Values that a comparison of all lanes finds in order. -/
theorem le_of_cmp (hw : 0 < w) (hx : Packs w n x f) (hy : Packs w n y g) (h : lanesLe w n (fill w (2 ^ (w - 1)) n) x y = true) :
    ∀ j < n, f j ≤ g j := fun j hj => by
  have := lanesLe_sound hw h j hj
  rwa [hx j, hy j, if_pos hj, if_pos hj] at this

end Packs
end LerProof
