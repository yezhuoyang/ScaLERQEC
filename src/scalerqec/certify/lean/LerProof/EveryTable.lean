import LerProof.EveryClosed
import LerProof.EveryPlane
/-!
# The program for all arcs

`Plan.run` computes `G`, `S` and `K = G · S`, looks for a number `X` with `B + K · X + tail ≤ den · X` by some turns, and then checks this and the size of the digits.  How `X` was
found does not matter.  `Plan.run_spec` says what follows from the answer `true`: `X` is `Closed`, and the digits of the last product are the arcs whose first error is not closer
than `ρ`.
-/
namespace LerProof

/-! ## Checks of all digits at once -/

/-- The remainder on the circle, for the kernel. -/
noncomputable def bend (b n x : Nat) : Nat := Nat.add (Nat.shiftRight x (Nat.mul b n)) (Nat.land x (Nat.sub (Nat.shiftLeft 1 (Nat.mul b n)) 1))

theorem bend_eq (b n x : Nat) : bend b n x = wrap (2 ^ b) n x := by
  show x >>> (b * n) + (x &&& (1 <<< (b * n) - 1)) = _
  rw [Nat.shiftLeft_eq, Nat.one_mul, Nat.and_two_pow_sub_one_eq_mod, Nat.shiftRight_eq_div_pow, Nat.pow_mul]; rfl

/-- The upper bits of `n` digits, from bit `c` on. -/
noncomputable def high (b n c : Nat) : Nat := repeated (2 ^ b) n (2 ^ b - 2 ^ c)

/-- No digit has one of these bits. -/
noncomputable def slight (H A : Nat) : Bool := Nat.beq (Nat.land A H) 0

/-- No digit of `A` is larger than the one of `C`. -/
noncomputable def under (H A C : Nat) : Bool := Nat.ble A C && slight H (Nat.sub C A)

section
variable {b n c A C : Nat}

private theorem high_dig {i : Nat} (hi : i < n) : dig (2 ^ b) (high b n c) i = 2 ^ b - 2 ^ c :=
  repeated_dig (Nat.sub_lt (Nat.two_pow_pos _) (Nat.two_pow_pos _)) hi

theorem slight_lt (hc : c ≤ b) (short : A < (2 ^ b) ^ n) (h : slight (high b n c) A = true) (i : Nat) : dig (2 ^ b) A i < 2 ^ c := by
  by_cases hi : i < n
  · exact dig_small hc (high_dig hi) (Nat.eq_of_beq_eq_true h)
  · rw [dig_none short (by omega)]; exact Nat.two_pow_pos _

theorem under_le (hb : 0 < b) (small : ∀ i, dig (2 ^ b) A i < 2 ^ (b - 1)) (short : C < (2 ^ b) ^ n) (h : under (high b n (b - 1)) A C = true) (i : Nat) :
    dig (2 ^ b) A i ≤ dig (2 ^ b) C i := by
  rw [under, Bool.and_eq_true] at h
  exact dig_le hb small (Nat.le_of_ble_eq_true h.1) short (fun i hi => high_dig hi) (Nat.eq_of_beq_eq_true h.2) i
end

/-- The digits of a list. -/
theorem value_dig {b : Nat} {l : List Nat} (small : ∀ a ∈ l, a < 2 ^ b) : value b l < (2 ^ b) ^ l.length ∧ ∀ i, dig (2 ^ b) (value b l) i = l.getD i 0 := by
  have E₀ := Nat.two_pow_pos b
  induction l with
  | nil => exact ⟨by simp [value], fun i => by simp [value, dig]⟩
  | cons a l ih =>
    obtain ⟨ha, small⟩ := List.forall_mem_cons.1 small
    obtain ⟨lt, ih⟩ := ih small
    rw [value_cons]
    refine ⟨?_, fun i => ?_⟩
    · have : (value b l + 1) * 2 ^ b ≤ (2 ^ b) ^ l.length * 2 ^ b := Nat.mul_le_mul_right _ lt
      rw [List.length_cons, Nat.pow_succ]
      rw [Nat.succ_mul] at this; omega
    · cases i with
      | zero => rw [dig, Nat.pow_zero, Nat.div_one, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt ha]; rfl
      | succ i =>
        rw [dig, Nat.pow_succ', ← Nat.div_div_eq_div_mul, Nat.add_mul_div_right _ _ E₀, Nat.div_eq_of_lt ha, Nat.zero_add]
        exact ih i

/-- The same row `m` times. -/
theorem rows_dig {b len m : Nat} {f : Nat → Nat} (small : ∀ i < len, f i < 2 ^ b) (pos : 0 < len) {p : Nat} (hp : p < len * m) :
    dig (2 ^ b) (repeated ((2 ^ b) ^ len) m (value b ((List.range len).map f))) p = f (p % len) := by
  have := value_dig (l := (List.range len).map f) fun a ha => by obtain ⟨i, hi, rfl⟩ := List.mem_map.1 ha; exact small i (List.mem_range.1 hi)
  rw [List.length_map, List.length_range] at this
  rw [repeated_row this.1 pos hp, this.2, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range (Nat.mod_lt _ pos)]; rfl

/-- A property of the first numbers. -/
noncomputable def below (n : Nat) (p : Nat → Bool) : Bool := (List.range n).rec true fun i _ s => p i && s

theorem below_all {n : Nat} {p : Nat → Bool} (h : below n p = true) : ∀ i < n, p i = true := by
  have : ∀ l : List Nat, (l.rec true fun i _ s => p i && s : Bool) = true → ∀ i ∈ l, p i = true := by
    intro l
    induction l with
    | nil => exact fun _ _ h => absurd h List.not_mem_nil
    | cons a l ih =>
      intro h
      obtain ⟨h, h'⟩ := (Bool.and_eq_true _ _).mp h
      exact List.forall_mem_cons.2 ⟨h, ih h'⟩
  exact fun i hi => this _ h i (List.mem_range.2 hi)

namespace Memory
open DecoderProof

/-! ## The program -/

/-- The numbers of one table. -/
structure Plan where
  frame : Frame
  /-- An error of the price `1` has the probability `1 / den`. -/
  den : Nat
  /-- The digits are in units of `1 / 2 ^ fine`. -/
  fine : Nat
  /-- One more unit that may be lost is worth the factor `steep / flat` if less than nothing is lost, and `rise / fall` if more. -/
  steep : Nat
  flat : Nat
  rise : Nat
  fall : Nat
  /-- The bound outside of the window, if nothing is lost: `start / starts`. -/
  start : Nat
  starts : Nat
  /-- The long gaps: `tail / tails`. -/
  tail : Nat
  tails : Nat
  /-- The gaps up to `cut` together, each as a power of `flat / steep` and of `fall / rise`, in units of `1 / steep ^ cut` and `1 / rise ^ cut`. -/
  lower : Nat
  upper : Nat
  /-- The turns that heed for `X`. -/
  turns : Nat
  /-- `1 / den` is a little less than `num / 2 ^ shift`. -/
  num : Nat
  shift : Nat

namespace Plan
variable (P : Plan) (W : Weights) (D : Nat) (fees : List Nat)

/-- A power of the loss, rounded down. -/
noncomputable def capAt (n s i : Nat) : Nat := force (Nat.add P.frame.cut P.frame.low) fun z => cond (Nat.blt i z)
  (Nat.div (Nat.mul n (Nat.pow P.flat (Nat.sub z i))) (Nat.mul s (Nat.pow P.steep (Nat.sub z i)))) (Nat.div (Nat.mul n (Nat.pow P.rise (Nat.sub i z))) (Nat.mul s (Nat.pow P.fall (Nat.sub i z))))

/-- The bound outside of the window, and the largest digit in it. -/
noncomputable def edgeAt (i : Nat) : Nat := Nat.add (P.capAt P.start P.starts i) (cond (Nat.ble P.frame.cut i && Nat.blt i (Nat.add P.frame.cut P.frame.size)) 0 1)

/-- What is added for the long gaps. -/
noncomputable def tailAt (i : Nat) : Nat := Nat.succ (P.capAt P.tail P.tails i)

/-- One digit for each loss, in all rows. -/
noncomputable def same (len : Nat) (f : Nat → Nat) : Nat := repeated ((2 ^ P.frame.bits) ^ len) P.frame.m (LerProof.value P.frame.bits ((List.range len).map f))

/-- The sum of `f` over the digits of a row. -/
noncomputable def histogram (b len H : Nat) (f : Nat → Nat) : Nat := (List.range len).rec 0 fun i _ s => Nat.add (Nat.mul (Nat.land (Nat.shiftRight H (Nat.mul b i)) (Nat.pred (2 ^ b))) (f i)) s

/-- A gap, with its digit one place higher, as a power of `f / s`. -/
noncomputable def worthAt (s f i : Nat) : Nat := Nat.mul (Nat.pow f (Nat.pred i)) (Nat.pow s (Nat.sub (Nat.succ P.frame.cut) i))

variable (b n s win soft tail more K B : Nat) in
/-- Some turns from `X = 0` on. -/
noncomputable def search (k : Nat → Bool) : Bool :=
  P.turns.rec (motive := fun _ => Nat → Bool) k (fun _ next Z => force (bend b n (Nat.mul K Z)) fun Y =>
    force (Nat.mul (Nat.add (Nat.land (Nat.add B (Nat.shiftRight Y s)) win) tail) P.num) fun A => force (Nat.add (Nat.land (Nat.shiftRight A P.shift) soft) more) next) 0

/-- **The program**: `basis G` is what the goal says itself, and `k` gets the gaps from `ρ` on and all arcs that begin with such a gap. -/
noncomputable def run (ρ : Nat) (basis : Nat → Nat) (k : Nat → Nat → Bool) : Bool :=
  force P.frame.bits fun b => force (P.frame.len W) fun len => force (len * P.frame.m) fun n => force (b * (W.top + 1)) fun s => force (b - 22) fun c =>
  force (comb (2 ^ b) len P.frame.m P.frame.cut (P.frame.cut + P.frame.size)) fun win => force (high b n (b - 1)) fun top => force (high b n c) fun up =>
  force (gapNumber W P.frame D) fun G => force (stepNumber W P.frame fees) fun S => force (bend b n (Nat.mul G S)) fun K => force (basis G) fun B =>
  force (P.same len P.edgeAt) fun edge => force (P.same len P.tailAt) fun tail =>
  force (Nat.land edge (comb (2 ^ b) len P.frame.m 0 P.frame.cut)) fun under₁ => force (Nat.land edge (comb (2 ^ b) len P.frame.m (P.frame.cut + P.frame.size) len)) fun under₂ =>
  force (Nat.div win (Nat.pred (2 ^ b))) fun one =>
  P.search (b := b) (n := n) (s := s) (win := win) (soft := Nat.mul one (Nat.pred (2 ^ (b - P.shift)))) (tail := tail) (more := Nat.add (Nat.add one one) (Nat.add under₁ under₂)) (K := K) (B := B) fun Z =>
  force (bend b n (Nat.mul K Z)) fun Y => force (Nat.add (Nat.land (Nat.add B (Nat.shiftRight Y s)) win) tail) fun A => force (Nat.mul P.den Z) fun C =>
  below len (fun i => Nat.blt (P.edgeAt i) (2 ^ c) && Nat.blt (P.tailAt i) (2 ^ c)) &&
  (Nat.blt C (Nat.shiftLeft 1 (b * n)) && Nat.blt B (Nat.shiftLeft 1 (b * n))) && (slight up Z && slight (high b n (b - 3)) Y && slight up B && slight up G && slight up S) &&
  (under top under₁ Z && under top under₂ Z && under top Z edge && under top A C) &&
  force (Nat.mul (Nat.mod G (Nat.pred (2 ^ b))) (Nat.mod S (Nat.pred (2 ^ b)))) (fun g => Nat.blt (Nat.succ g) (2 ^ b) && Nat.blt (Nat.succ (Nat.mul g (Nat.mod Z (Nat.pred (2 ^ b))))) (2 ^ b)) &&
  force (Nat.mod G (Nat.pred (2 ^ (b * len)))) (fun H => Nat.ble (histogram b len H (P.worthAt P.steep P.flat)) P.lower && Nat.ble (histogram b len H (P.worthAt P.rise P.fall)) P.upper) &&
  force (Nat.land G (comb (2 ^ b) len P.frame.m (ρ + 1) (P.frame.cut + 2))) fun G' => force (bend b n (Nat.mul (bend b n (Nat.mul G' S)) Z)) fun Y' => k G' Y'

/-! ## The goal is a place -/

/-- One digit for each loss from the first position on, `n` of them. -/
noncomputable def stair (n i : Nat) : Nat := Nat.mul (Nat.div (Nat.pred (2 ^ (P.frame.bits * n))) (Nat.pred (2 ^ P.frame.bits))) (2 ^ (P.frame.bits * i))

/-- A gap that ends `t` rows later, with every loss from its weight less `w` on, each worth `c`. -/
noncomputable def beach (w t c G : Nat) : Nat := bend P.frame.bits (P.frame.len W * P.frame.m)
  (Nat.mul G (Nat.mul c (P.stair (P.frame.size - P.frame.low + w) (P.frame.len W * t + (P.frame.low + P.frame.cut - 1 - w)))))

/-- The rows of the levels `1`, …, `d - 1`, each with every loss from the way to the side on. -/
noncomputable def banks (c n : Nat) : Nat := (List.range n).rec 0 fun t _ s => Nat.add (Nat.mul c (P.stair (P.frame.size - P.frame.low - W.near (t + 1))
  (P.frame.len W * (t + 1) + (P.frame.low + P.frame.cut + W.near (t + 1))))) s

/-- A side is reached from each level, or with an error that ends there and costs `n / den`. -/
noncomputable def ashore (d n G : Nat) : Nat := Nat.land (Nat.add (P.beach W W.side 1 (Nat.mul n (2 ^ P.fine)) G) (P.banks W (Nat.mul P.den (2 ^ P.fine)) (d - 1)))
  (Nat.sub (2 ^ (P.frame.bits * (P.frame.len W * d))) (2 ^ (P.frame.bits * P.frame.len W)))

/-- The place is reached with every loss from the gap to it on, if this gap is not shorter than `ρ`. -/
noncomputable def reached (ρ G : Nat) : Nat :=
  P.beach W 0 0 (Nat.mul P.den (2 ^ P.fine)) (Nat.land G (comb (2 ^ P.frame.bits) (P.frame.len W) P.frame.m (ρ + 1) (P.frame.cut + 2)))
end Plan
end Memory
end LerProof
