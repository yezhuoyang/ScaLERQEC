import LerProof.EveryDecoder
/-!
# All independent flips in the noise SD6

`memory_shakes` takes one flip of each data qubit and layer out of the noise.  Here all of them are taken: the noise of a gate flips what its
control flips, what its target flips, and both, each with the probability `4 p / 15`, independently, and then there is a rest that is
independent of them (`Shakes.keep3`).  The list `flipsFrom d t n` has the flips of the layers `t`, …, `t + n` and of the rounds between them, each
with its two ends and its rate in units of `p / 15`; a layer later is the same list with later ends (`flipsFrom_later`).
-/
namespace LerProof.Memory
open DecoderProof Track

variable {d den : Nat} {view : (Nat → Bool) → Nat} {R : Nat → Nat} {ops : List Op} {F : Cell → Nat} {fs : List (Rat × Nat)}

/-- **The noise of a gate** has three independent flips in it. -/
theorem Shakes.keep3 (h : Shakes d den view R ops F fs) {l : List Fault} {A B : Nat} {x : Rat} (x₀ : 0 ≤ x) (x₁ : 4 * x ≤ 1)
    (acts : ∀ (f : Nat → Rat), rsum (options (fun n => F (seat d n)) (fun _ => 0) R den l 1) (fun b => b.1 * f b.2) =
      (1 - 3 * x) * f 0 + x * f A + x * f B + x * f (A ^^^ B)) :
    Shakes d den view R (.noise l :: ops) F ((x, A) :: (x, B) :: (x, A ^^^ B) :: fs) := by
  obtain ⟨tr, μ, nonneg, one, law⟩ := h
  have noisy (g : Nat → Rat) (s : PauliFrame) : outcome den (fun s => g (view s.m)) (.noise l :: ops) s =
      rsum (options (fun n => F (seat d n)) (fun _ => 0) R den l 1) fun b => b.1 *
        rsum μ fun a => a.1 * flipping fs fun v => g (view (Sweep.finish (.noise l :: ops) s).m ^^^ b.2 ^^^ (a.2 ^^^ v)) := by
    show oneOf den (outcome den (fun s => g (view s.m)) ops) s l 1 = _
    rw [show outcome den (fun s => g (view s.m)) ops = _ from funext (law g)]
    exact options_sum tr (fun u => rsum μ fun a => a.1 * flipping fs fun v => g (u ^^^ (a.2 ^^^ v))) s l 1
  -- the rest: `θ` for each of the three
  have big : 0 < (1 - 2 * x) * (1 - 2 * x) := Rat.mul_pos (by grind) (by grind)
  have inv := Rat.mul_inv_cancel _ (Rat.ne_of_gt big)
  have inv₀ := Rat.le_of_lt (Rat.inv_pos.2 big)
  let θ := x * x * ((1 - 2 * x) * (1 - 2 * x))⁻¹
  have θ₀ : 0 ≤ θ := Rat.mul_nonneg (Rat.mul_nonneg x₀ x₀) inv₀
  have θ_eq : θ * ((1 - 2 * x) * (1 - 2 * x)) = x * x := by simp only [θ]; rw [Rat.mul_assoc, Rat.mul_comm _⁻¹, inv, Rat.mul_one]
  have θ₁ : 3 * θ ≤ 1 := by
    have less : 3 * (x * x) ≤ (1 - 2 * x) * (1 - 2 * x) := by
      have := Rat.mul_nonneg (show 0 ≤ 1 - 4 * x by grind) x₀
      have := Rat.mul_nonneg (show 0 ≤ 1 - 4 * x by grind) (show (0 : Rat) ≤ 1 by decide)
      grind
    have := Rat.mul_le_mul_of_nonneg_right less inv₀
    rw [inv] at this
    simp only [θ]; grind
  have four : ∀ a ∈ [((1 : Rat) - 3 * θ, 0), (θ, A), (θ, B), (θ, A ^^^ B)], 0 ≤ a.1 := by
    intro a ha
    simp only [List.mem_cons, List.not_mem_nil, or_false] at ha
    rcases ha with rfl | rfl | rfl | rfl
    · show 0 ≤ 1 - 3 * θ; grind
    all_goals exact θ₀
  refine ⟨tr, Loses.plus [(1 - 3 * θ, 0), (θ, A), (θ, B), (θ, A ^^^ B)] μ, Loses.plus_nonneg four nonneg, ?_, fun g s => ?_⟩
  · have := Loses.rsum_plus [(1 - 3 * θ, 0), (θ, A), (θ, B), (θ, A ^^^ B)] μ fun _ => 1
    simp only [Rat.mul_one, one, rsum_cons, rsum_nil] at this
    rw [this]; grind
  · let u := view (Sweep.finish (.noise l :: ops) s).m
    let H : Nat → Rat := fun y => rsum μ fun a => a.1 * flipping fs fun v => g (u ^^^ (y ^^^ (a.2 ^^^ v)))
    have left : outcome den (fun s => g (view s.m)) (.noise l :: ops) s = (1 - 3 * x) * H 0 + x * H A + x * H B + x * H (A ^^^ B) := by
      rw [noisy, ← acts H]
      exact rsum_congr fun b _ => by simp only [H, u, Nat.xor_assoc]
    have right (y : Nat) : rsum μ (fun a => a.1 * flipping ((x, A) :: (x, B) :: (x, A ^^^ B) :: fs) fun v => g (u ^^^ (y ^^^ a.2 ^^^ v))) =
        (1 - 3 * x + 3 * x * x) * H y + (x - x * x) * H (y ^^^ A) + (x - x * x) * H (y ^^^ B) + (x - x * x) * H (y ^^^ (A ^^^ B)) := by
      simp only [H]
      rw [← rsum_mul, ← rsum_mul, ← rsum_mul, ← rsum_mul, ← rsum_add, ← rsum_add, ← rsum_add]
      refine rsum_congr fun a _ => ?_
      have move (e v : Nat) : y ^^^ a.2 ^^^ (e ^^^ v) = y ^^^ e ^^^ (a.2 ^^^ v) := by
        rw [Nat.xor_assoc, Nat.xor_assoc, ← Nat.xor_assoc a.2, Nat.xor_comm a.2, Nat.xor_assoc]
      have e₁ (v : Nat) : A ^^^ (A ^^^ v) = v := by rw [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]
      have e₂ (v : Nat) : A ^^^ (A ^^^ B ^^^ v) = B ^^^ v := by rw [← Nat.xor_assoc, ← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]
      have e₃ (v : Nat) : B ^^^ (A ^^^ B ^^^ v) = A ^^^ v := by
        rw [Nat.xor_comm A B, ← Nat.xor_assoc, ← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]
      have e₄ (v : Nat) : A ^^^ (B ^^^ v) = A ^^^ B ^^^ v := (Nat.xor_assoc ..).symm
      have back (v : Nat) : y ^^^ (a.2 ^^^ v) = y ^^^ a.2 ^^^ v := (Nat.xor_assoc ..).symm
      simp only [flipping, e₁, e₂, e₃, e₄, move, back]
      grind
    rw [left, Loses.rsum_plus _ _ fun y => flipping ((x, A) :: (x, B) :: (x, A ^^^ B) :: fs) fun v => g (u ^^^ (y ^^^ v))]
    have c₁ : A ^^^ (A ^^^ B) = B := by rw [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]
    have c₂ : B ^^^ (A ^^^ B) = A := by rw [Nat.xor_comm A B, ← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]
    have c₃ : A ^^^ B ^^^ A = B := by rw [Nat.xor_comm A B, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
    have c₄ : A ^^^ B ^^^ B = A := by rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
    simp only [rsum_cons, rsum_nil, right, Nat.zero_xor, Nat.xor_self, c₁, c₂, c₃, c₄, Nat.xor_comm B A]
    grind

theorem Shakes.keeps3 {α : Type} {l : List α} {faults : α → List Fault} {A B : α → Nat} {x : Rat} (h : Shakes d den view R ops F fs)
    (x₀ : 0 ≤ x) (x₁ : 4 * x ≤ 1)
    (acts : ∀ y ∈ l, ∀ (f : Nat → Rat), rsum (options (fun n => F (seat d n)) (fun _ => 0) R den (faults y) 1) (fun b => b.1 * f b.2) =
      (1 - 3 * x) * f 0 + x * f (A y) + x * f (B y) + x * f (A y ^^^ B y)) :
    Shakes d den view R (l.map (fun y => .noise (faults y)) ++ ops) F (l.flatMap (fun y => [(x, A y), (x, B y), (x, A y ^^^ B y)]) ++ fs) := by
  induction l with
  | nil => exact h
  | cons y l ih => exact (ih fun z hz => acts z (.tail _ hz)).keep3 x₀ x₁ (acts y (.head _))

/-- The errors on two qubits: four of fifteen have an `X` on the first one only, four on the second one only, and four on both. -/
theorem depolarize2_options {p : Nat} {q q' : Cell} (hq : q.1 ≤ 2 * d) (hq' : q'.1 ≤ 2 * d) (f : Nat → Rat) :
    rsum (options (fun n => F (seat d n)) (fun _ => 0) R den [
      ⟨p, [num d q'], [], []⟩, ⟨p, [num d q'], [num d q'], []⟩, ⟨p, [], [num d q'], []⟩,
      ⟨p, [num d q], [], []⟩, ⟨p, [num d q, num d q'], [], []⟩, ⟨p, [num d q, num d q'], [num d q'], []⟩, ⟨p, [num d q], [num d q'], []⟩,
      ⟨p, [num d q], [num d q], []⟩, ⟨p, [num d q, num d q'], [num d q], []⟩, ⟨p, [num d q, num d q'], [num d q, num d q'], []⟩,
      ⟨p, [num d q], [num d q, num d q'], []⟩,
      ⟨p, [], [num d q], []⟩, ⟨p, [num d q'], [num d q], []⟩, ⟨p, [num d q'], [num d q, num d q'], []⟩, ⟨p, [], [num d q, num d q'], []⟩] 1)
      (fun b => b.1 * f b.2) =
      (1 - 3 * (4 * ((p : Rat) / den))) * f 0 + 4 * ((p : Rat) / den) * f (F q) + 4 * ((p : Rat) / den) * f (F q') + 4 * ((p : Rat) / den) * f (F q ^^^ F q') := by
  simp only [options, effect, combine, seat_num hq, seat_num hq', Nat.xor_zero, rsum_cons, rsum_nil, Rat.add_zero]; grind

/-! ## The list of flips -/

/-- A flip: its rate in units of `p / 15`, and its two ends, if it has any. -/
abbrev Entry := Nat × Option (Point × Point)

variable (d) in
/-- The flips in the noise of step `s` of round `t`. -/
def stepFlips (t s : Nat) : List Entry :=
  (gates d s).flatMap (fun g => [(4, ends d t (s + 1) g.1), (4, ends d t (s + 1) g.2), (4, ends d t s g.1)]) ++
    (idle d s).map fun q => (10, ends d t (s + 1) q)

variable (d) in
/-- The flips of the data qubits in layer `t`. -/
def dataFlips (t : Nat) : List Entry := (datas d).map fun q => (10, ends d t 0 q)

variable (d) in
/-- The flips of the four steps of round `t`. -/
def roundFlips (t : Nat) : List Entry := stepFlips d t 0 ++ (stepFlips d t 1 ++ (stepFlips d t 2 ++ stepFlips d t 3))

variable (d) in
/-- **The flips of the layers `t`, …, `t + n`**, and of the rounds between them. -/
def flipsFrom : Nat → Nat → List Entry
  | t, 0 => dataFlips d t
  | t, n + 1 => dataFlips d t ++ (roundFlips d t ++ flipsFrom (t + 1) n)

theorem flipsFrom_split (n m : Nat) : ∀ t, flipsFrom d t (n + 1 + m) = flipsFrom d t n ++ (roundFlips d (t + n) ++ flipsFrom d (t + n + 1) m) := by
  induction n with
  | zero => intro t; rw [show 0 + 1 + m = m + 1 by omega]; rfl
  | succ n ih =>
    intro t
    rw [show n + 1 + 1 + m = (n + 1 + m) + 1 by omega, flipsFrom, ih, flipsFrom, show t + 1 + n = t + (n + 1) by omega]
    simp only [List.append_assoc]

/-- The same place, `u` layers later. -/
def later (u : Nat) (P : Point) : Point := (P.1, P.2.1, P.2.2 + u)

def Entry.later (u : Nat) (e : Entry) : Entry := (e.1, e.2.map fun p => (Memory.later u p.1, Memory.later u p.2))

theorem ends_later (u t s : Nat) (q : Cell) : ends d (t + u) s q = (ends d t s q).map fun p => (later u p.1, later u p.2) := by
  have move (x y t' : Nat) : seen x y (t' + u) = later u (seen x y t') := by simp only [seen, later, Nat.add_assoc]
  have next : t + u + 1 = t + 1 + u := by omega
  unfold ends
  split
  · split <;> simp only [Option.map_some, next, ← move] <;> congr 2 <;> congr 1 <;> split <;> rfl
  · split
    · simp only [Option.map_some, next, move]
    · split
      · split
        · simp only [Option.map_some, move]
        · split
          · simp only [Option.map_some, next, move]
          · split
            · simp only [Option.map_some, next, move]
            · rfl
      · rfl

theorem dataFlips_later (u t : Nat) : dataFlips d (t + u) = (dataFlips d t).map (Entry.later u) := by
  rw [dataFlips, dataFlips, List.map_map]; exact List.map_congr_left fun q _ => by simp only [Function.comp, Entry.later, ends_later]

theorem roundFlips_later (u t : Nat) : roundFlips d (t + u) = (roundFlips d t).map (Entry.later u) := by
  have steps (s : Nat) : stepFlips d (t + u) s = (stepFlips d t s).map (Entry.later u) := by
    simp only [stepFlips, List.map_append, List.map_flatMap, List.map_map, List.map_cons, List.map_nil, Function.comp_def, Entry.later, ends_later]
  simp only [roundFlips, steps, List.map_append]

theorem flipsFrom_later (u n : Nat) : ∀ t, flipsFrom d (t + u) n = (flipsFrom d t n).map (Entry.later u) := by
  induction n with
  | zero => exact dataFlips_later u
  | succ n ih => intro t; rw [flipsFrom, flipsFrom, dataFlips_later, roundFlips_later, show t + u + 1 = t + 1 + u by omega, ih, List.map_append, List.map_append]

/-! ## The noise has all these flips -/

variable {r a b t : Nat}

variable (d r) in
/-- What is seen of an entry, with the probability `x` for one unit. -/
def Entry.flip (x : Rat) (e : Entry) : Rat × Nat := (e.1 * x, e.2.elim 0 fun p => code d r p.1 ^^^ code d r p.2)

section
variable (pos : 0 < b) (small : 4 * a ≤ b)
include pos small

private theorem unit_bounds : 0 ≤ (a : Rat) / (15 * b : Nat) ∧ 60 * ((a : Rat) / (15 * b : Nat)) ≤ 1 := by
  have b₀ : (0 : Rat) < (15 * b : Nat) := by exact_mod_cast (show 0 < 15 * b by omega)
  have h : (60 * a : Rat) ≤ (15 * b : Nat) := by exact_mod_cast (show 60 * a ≤ 15 * b by omega)
  have := Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt (Rat.inv_pos.2 b₀))
  rw [Rat.mul_assoc, Rat.mul_inv_cancel _ (Rat.ne_of_gt b₀), ← Rat.div_def] at this
  exact ⟨ratio_nonneg _ _, this⟩

omit pos small in
private theorem ten : 2 * (((5 * a : Nat) : Rat) / (15 * b : Nat)) = 10 * ((a : Rat) / (15 * b : Nat)) := by
  rw [Rat.natCast_mul 5 a]; have : ((5 : Nat) : Rat) = 5 := rfl
  grind

theorem all_step (hd : 0 < d) {s : Nat} (hs : s < 4) (h : Shaken d r a b ops (Memory.flip d r t (s + 1)) fs) :
    Shaken d r a b (step d a s ++ ops) (Memory.flip d r t s) ((stepFlips d t s).map (Entry.flip d r (a / (15 * b : Nat))) ++ fs) := by
  obtain ⟨x₀, x₁⟩ := unit_bounds pos small
  have here : ∀ q ∈ idle d s, q.1 ≤ 2 * d := fun q hq => by
    rcases List.mem_append.1 (List.mem_filter.1 hq).1 with h | h
    · exact (List.mem_append.1 h).elim right_data right_X
    · exact right_Z h
  have single := Shakes.keeps (l := idle d s) (faults := fun q => _) (E := Memory.flip d r t (s + 1)) (ρ := 10 * (a / (15 * b : Nat)))
    (q := 10 * (a / (15 * b : Nat))) (θ := 0) h Rat.le_refl (by decide) (by grind) fun q hq f => by
      rw [← ten]; exact depolarize1_options (p := 5 * a) (here q hq) f
  have double := Shakes.keeps3 (l := gates d s) (faults := fun g => _) (A := fun g => Memory.flip d r t (s + 1) g.1)
    (B := fun g => Memory.flip d r t (s + 1) g.2) (x := 4 * (a / (15 * b : Nat))) single (by grind) (by grind) fun g hg f =>
      depolarize2_options (p := a) (gates_here g hg).1 (gates_here g hg).2 f
  have turned := (Shakes.through _).step hd hs double
  rw [step, List.append_assoc, List.append_assoc]
  refine (congrArg (Shaken d r a b _ _) ?_).mp turned
  rw [stepFlips, List.map_append, List.map_map, List.map_flatMap, List.append_assoc]
  congr 1
  rw [List.flatMap, List.flatMap]
  refine congrArg List.flatten (List.map_congr_left fun g hg => ?_)
  simp only [List.map_cons, List.map_nil, Entry.flip]
  rw [← flip_on hs g hg]; rfl

theorem all_round (hd : 0 < d) (h : Shaken d r a b ops (Memory.flip d r t 4) fs) :
    Shaken d r a b (step d a 0 ++ (step d a 1 ++ (step d a 2 ++ (step d a 3 ++ ops)))) (Memory.flip d r t 0)
      ((roundFlips d t).map (Entry.flip d r (a / (15 * b : Nat))) ++ fs) := by
  have := all_step pos small hd (s := 0) (by omega) (all_step pos small hd (s := 1) (by omega) (all_step pos small hd (s := 2) (by omega)
    (all_step pos small hd (s := 3) (by omega) h)))
  simpa only [roundFlips, List.map_append, List.append_assoc] using this

omit pos small in
private theorem data_layer (u : Nat) : (datas d).map (fun c => (rate a b, across d r u c)) = (dataFlips d u).map (Entry.flip d r (a / (15 * b : Nat))) := by
  rw [dataFlips, List.map_map]
  refine List.map_congr_left fun q hq => ?_
  rw [← flip_first (mem_datas.1 hq)]
  exact Prod.ext (ten) rfl

theorem all_rounds (odd : d % 2 = 1) (n : Nat) : ∀ t, t + n + 1 = r → Shaken d r a b (rounds d a t n) (Memory.flip d r t 0)
    ((roundFlips d t ++ flipsFrom d (t + 1) n).map (Entry.flip d r (a / (15 * b : Nat)))) := by
  induction n with
  | zero =>
    intro t ht
    have := all_round pos small (d := d) (by omega) (shaken_finish odd ht pos (by omega))
    rw [layers_succ, data_layer] at this
    simpa only [List.map_append, layers, List.range', List.flatMap_nil, List.append_nil, flipsFrom, rounds] using this
  | succ n ih =>
    intro t ht
    have := all_round pos small (d := d) (by omega) (shaken_between odd (by omega) (by omega) (ih (t + 1) (by omega)))
    rw [data_layer] at this
    simpa only [List.map_append, flipsFrom, rounds, List.append_assoc] using this

/-- **SD6 has all flips of `flipsFrom d 0 r` in it**, independently of each other and of the rest. -/
theorem memory_all (odd : d % 2 = 1) (hr : 1 ≤ r) :
    ∃ F, Shaken d r a b (memory d r a b).ops F ((flipsFrom d 0 r).map (Entry.flip d r (a / (15 * b : Nat)))) := by
  obtain ⟨θ, θ₀, θ₁, is⟩ := rate_more (a := a) pos (by omega)
  have all := all_rounds (r := r) pos small odd (r - 1) 0 (by omega)
  have checks := (Shakes.through _).startX (Shaken.drop_flips (show a ≤ b by omega) (l := checksX d) ((Shakes.through _).startZ
    (Shaken.drop_flips (show a ≤ b by omega) (l := checksZ d) all).1)).2
  have data := Shakes.keeps (l := datas d) (faults := fun q => _) (E := across d r 0) checks θ₀ θ₁ is fun q hq f => by
    have here := mem_datas.1 hq
    rw [← flip_first here, ← show flipData d r q = Memory.flip d r 0 0 q from if_neg fun z => not_data_Z z here]
    exact flipX_options (p := 15 * a) (right_data hq) f
  refine ⟨fun q => if Data d q then 0 else flipData d r q, ?_⟩
  rw [data_layer] at data
  obtain ⟨n, rfl⟩ : ∃ n, r = n + 1 := ⟨r - 1, by omega⟩
  have := (Shakes.through _).startData data
  simp only [memory, start, List.append_assoc, flipsFrom, List.map_append, Nat.zero_add, Nat.add_sub_cancel] at this ⊢
  exact this
end

end LerProof.Memory
