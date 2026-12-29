import LerProof.EveryNoise
import LerProof.EveryStraight
/-!
# How likely a given set of errors is, and no other

`EveryNoise` finds the independent flips `flipsFrom d 0 r` in the noise SD6 of a memory, and a rest that is independent of them.  Here the rest is quiet: for
every event `A` about what is seen of the errors,

    ℙ[A] ≥ κ · ℙ[ the flips alone make A ]        κ = (1 - p)^((d² - 1) r) · (1 - 2p/5)^(2 d²) · (1 - (8p/15)²)^(4 d (d - 1) r)

The first factor is for the preparations and measurements of the checks `Z`.  The second one is for the data qubits in the first and in the last layer, which are prepared and
measured with the probability `p` and not `2p/3`.  The third one is small: the three flips of a gate are not quite independent (`Calm.gates`).
-/
namespace LerProof.Memory
open DecoderProof Track

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

variable (d den : Nat) (view : (Nat → Bool) → Nat) (R : Nat → Nat)

/-- **At least so likely.**  The operations `ops` are the last ones, and `F` is what one more `X` flips before them.  Whatever is asked of what is seen in the end,
the flips `fs` alone make it with the probability `P`, and then all of the noise makes it with at least the probability `κ P`. -/
structure Calm (κ : Rat) (ops : List Op) (F : Cell → Nat) (fs : List (Rat × Nat)) : Prop where
  tracks : Tracks (fun s => view (Sweep.finish ops s).m) (fun n => F (seat d n)) (fun _ => 0) R
  nonneg : 0 ≤ κ
  rates : ∀ a ∈ fs, 0 ≤ a.1 ∧ a.1 ≤ 1
  least : ∀ g : Nat → Rat, (∀ u, 0 ≤ g u) → ∀ s : PauliFrame,
    κ * flipping fs (fun v => g (view (Sweep.finish ops s).m ^^^ v)) ≤ outcome den (fun s => g (view s.m)) ops s

variable {d den view R} {κ : Rat} {ops : List Op} {F : Cell → Nat} {fs : List (Rat × Nat)}

private theorem oneOf_le {f g : PauliFrame → Rat} (h : ∀ s, f s ≤ g s) (s : PauliFrame) (l : List Fault) (rest : Rat)
    (small : (((l.map Fault.p).sum : Nat) : Rat) / den ≤ rest) : oneOf den f s l rest ≤ oneOf den g s l rest := by
  induction l generalizing rest with
  | nil => exact Rat.mul_le_mul_of_nonneg_left (h s) (Rat.le_trans (ratio_nonneg _ _) small)
  | cons a l ih =>
    rw [List.map_cons, List.sum_cons, Rat.natCast_add, Rat.div_def, Rat.add_mul, ← Rat.div_def, ← Rat.div_def] at small
    have := Rat.mul_le_mul_of_nonneg_left (h (s.hit a)) (ratio_nonneg a.p den)
    have := ih (rest - (a.p : Rat) / den) (by grind)
    rw [oneOf, oneOf]; grind

theorem part_le_one' {p : Nat} (small : p ≤ den) : (p : Rat) / den ≤ 1 := by
  by_cases z : den = 0
  · subst z
    rw [show ((0 : Nat) : Rat) = 0 from rfl, Rat.div_def, Rat.inv_zero, Rat.mul_zero]; decide
  · have pos : (0 : Rat) < den := by exact_mod_cast Nat.pos_of_ne_zero z
    have := Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 small) (Rat.le_of_lt (Rat.inv_pos.2 pos))
    rwa [Rat.mul_inv_cancel _ (Rat.ne_of_gt pos), ← Rat.div_def] at this

theorem flipping_mul (c : Rat) (l : List (Rat × Nat)) : ∀ f : Nat → Rat, flipping l (fun u => c * f u) = c * flipping l f := by
  induction l with
  | nil => exact fun _ => rfl
  | cons a l ih => intro f; rw [flipping, flipping, ih, ih]; grind

namespace Calm

theorem nil (hv : Views R view) : Calm d den view R 1 [] (fun _ => 0) [] :=
  ⟨⟨fun _ _ => (Nat.xor_zero _).symm, fun _ _ => (Nat.xor_zero _).symm, fun s => hv s.m⟩, by decide, nofun, fun g _ s => le_of_same (by
    simp only [outcome, flipping, Rat.one_mul, Nat.xor_zero]; rfl)⟩

theorem through (κ : Rat) (fs : List (Rat × Nat)) : Through d R fun ops F => Calm d den view R κ ops F fs where
  gate := fun {ops F F' op} h hop x z => by
    refine ⟨by have := h.tracks.before op; rwa [funext x, funext z] at this, h.nonneg, h.rates, fun g g₀ s => ?_⟩
    have : outcome den (fun s => g (view s.m)) (op :: ops) s = outcome den (fun s => g (view s.m)) ops (op.spread s) := by
      cases op <;> first | rfl | exact absurd rfl (hop _)
    rw [this]; exact h.least g g₀ _

/-- **Noise**: the flips `es` alone do what it does, with at least the factor `c`. -/
theorem noise (h : Calm d den view R κ ops F fs) {l : List Fault} (small : (l.map Fault.p).sum ≤ den) {c : Rat} (c₀ : 0 ≤ c) {es : List (Rat × Nat)}
    (rates : ∀ a ∈ es, 0 ≤ a.1 ∧ a.1 ≤ 1)
    (acts : ∀ f : Nat → Rat, (∀ u, 0 ≤ f u) → c * flipping es f ≤ rsum (options (fun n => F (seat d n)) (fun _ => 0) R den l 1) fun b => b.1 * f b.2) :
    Calm d den view R (κ * c) (.noise l :: ops) F (es ++ fs) := by
  refine ⟨h.tracks, Rat.mul_nonneg h.nonneg c₀, fun a ha => (List.mem_append.1 ha).elim (rates a) (h.rates a), fun g g₀ s => ?_⟩
  let H : Nat → Rat := fun u => κ * flipping fs fun v => g (u ^^^ v)
  have H₀ : ∀ u, 0 ≤ H u := fun u => Rat.mul_nonneg h.nonneg (Ways.flipping_nonneg h.rates fun _ => g₀ _)
  have first : oneOf den (fun s => H (view (Sweep.finish ops s).m)) s l 1 ≤ outcome den (fun s => g (view s.m)) (.noise l :: ops) s :=
    oneOf_le (fun s => h.least g g₀ s) s l 1 (part_le_one' small)
  have second := options_sum (den := den) h.tracks H s l 1
  have third := acts (fun u => H (view (Sweep.finish ops s).m ^^^ u)) fun _ => H₀ _
  refine Rat.le_trans (le_of_same ?_) (Rat.le_trans third (second ▸ first))
  show κ * c * flipping (es ++ fs) (fun v => g (view (Sweep.finish ops s).m ^^^ v)) = _
  rw [flipping_append]
  simp only [H, Nat.xor_assoc]
  rw [flipping_mul]; grind

/-- Noise that flips `E` with the probability `ρ` happens not to flip anything. -/
theorem drop (h : Calm d den view R κ ops F fs) {l : List Fault} (small : (l.map Fault.p).sum ≤ den) {E : Nat} {ρ : Rat} (ρ₀ : 0 ≤ ρ) (ρ₁ : ρ ≤ 1)
    (acts : ∀ (f : Nat → Rat), rsum (options (fun n => F (seat d n)) (fun _ => 0) R den l 1) (fun b => b.1 * f b.2) = ρ * f E + (1 - ρ) * f 0) :
    Calm d den view R (κ * (1 - ρ)) (.noise l :: ops) F fs :=
  h.noise (es := []) small (by grind) nofun fun f f₀ => by
    rw [acts]; have := Rat.mul_nonneg ρ₀ (f₀ E); show (1 - ρ) * f 0 ≤ _; grind

/-- Noise of which nothing is seen. -/
theorem unseen (h : Calm d den view R κ ops F fs) {l : List Fault} (small : (l.map Fault.p).sum ≤ den)
    (acts : ∀ (f : Nat → Rat), rsum (options (fun n => F (seat d n)) (fun _ => 0) R den l 1) (fun b => b.1 * f b.2) = f 0) :
    Calm d den view R κ (.noise l :: ops) F fs := by
  have := h.noise (es := []) small (c := 1) (by decide) nofun fun f _ => le_of_same (by rw [acts, Rat.one_mul]; rfl)
  rwa [Rat.mul_one] at this

/-- Noise that flips `E` with the probability `ρ` is a flip with a smaller probability `q`, but for the factor `c`. -/
theorem keep (h : Calm d den view R κ ops F fs) {l : List Fault} (small : (l.map Fault.p).sum ≤ den) {E : Nat} {ρ q c : Rat} (c₀ : 0 ≤ c) (q₀ : 0 ≤ q) (q₁ : q ≤ 1)
    (one : c * q ≤ ρ) (other : c * (1 - q) ≤ 1 - ρ)
    (acts : ∀ (f : Nat → Rat), rsum (options (fun n => F (seat d n)) (fun _ => 0) R den l 1) (fun b => b.1 * f b.2) = ρ * f E + (1 - ρ) * f 0) :
    Calm d den view R (κ * c) (.noise l :: ops) F ((q, E) :: fs) :=
  h.noise (es := [(q, E)]) small c₀ (fun a ha => by rw [List.mem_singleton.1 ha]; exact ⟨q₀, q₁⟩) fun f f₀ => by
    have a := Rat.mul_le_mul_of_nonneg_right one (f₀ E)
    have b := Rat.mul_le_mul_of_nonneg_right other (f₀ 0)
    rw [acts]; simp only [flipping, Nat.xor_zero]; grind

/-- **The noise of a gate** is three independent flips, but for the factor `1 - 4 x²`. -/
theorem keep3 (h : Calm d den view R κ ops F fs) {l : List Fault} (small : (l.map Fault.p).sum ≤ den) {A B : Nat} {x : Rat} (x₀ : 0 ≤ x) (x₁ : 12 * x ≤ 1)
    (acts : ∀ (f : Nat → Rat), rsum (options (fun n => F (seat d n)) (fun _ => 0) R den l 1) (fun b => b.1 * f b.2) =
      (1 - 3 * x) * f 0 + x * f A + x * f B + x * f (A ^^^ B)) :
    Calm d den view R (κ * (1 - 4 * x * x)) (.noise l :: ops) F ((x, A) :: (x, B) :: (x, A ^^^ B) :: fs) := by
  have xx : 0 ≤ x * x := Rat.mul_nonneg x₀ x₀
  have xx₁ : 12 * (x * x) ≤ x := by have := Rat.mul_le_mul_of_nonneg_right x₁ x₀; grind
  have c₀ : 0 ≤ 1 - 4 * x * x := by grind
  refine h.noise (es := [(x, A), (x, B), (x, A ^^^ B)]) small c₀ (fun a ha => ?_) fun f f₀ => ?_
  · simp only [List.mem_cons, List.not_mem_nil, or_false] at ha
    rcases ha with rfl | rfl | rfl <;> exact ⟨x₀, by show x ≤ 1; grind⟩
  · have c₁ : A ^^^ (A ^^^ B) = B := by rw [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]
    have c₂ : B ^^^ (A ^^^ B) = A := by rw [Nat.xor_comm A B, ← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]
    -- the four factors
    have none : (1 - 4 * x * x) * (1 - 3 * x + 3 * x * x) ≤ 1 - 3 * x := by
      have a := Rat.mul_le_mul_of_nonneg_left x₁ xx
      have b := Rat.mul_nonneg xx xx
      grind
    have some : (1 - 4 * x * x) * (x - x * x) ≤ x := by
      have a := Rat.mul_nonneg c₀ xx
      have b := Rat.mul_nonneg xx x₀
      grind
    have a := Rat.mul_le_mul_of_nonneg_right none (f₀ 0)
    have b := Rat.mul_le_mul_of_nonneg_right some (f₀ A)
    have c := Rat.mul_le_mul_of_nonneg_right some (f₀ B)
    have e := Rat.mul_le_mul_of_nonneg_right some (f₀ (A ^^^ B))
    rw [acts]; simp only [flipping, Nat.xor_zero, c₁, c₂]; grind

/-! ## Layers of noise -/

private theorem more (κ c : Rat) (n : Nat) : κ * c ^ n * c = κ * c ^ (n + 1) := by rw [Rat.pow_succ, Rat.mul_assoc]

section
variable {α : Type} {l : List α} {faults : α → List Fault}

theorem drops (h : Calm d den view R κ ops F fs) (small : ∀ x ∈ l, ((faults x).map Fault.p).sum ≤ den) {E : α → Nat} {ρ : Rat} (ρ₀ : 0 ≤ ρ) (ρ₁ : ρ ≤ 1)
    (acts : ∀ x ∈ l, ∀ (f : Nat → Rat), rsum (options (fun n => F (seat d n)) (fun _ => 0) R den (faults x) 1) (fun b => b.1 * f b.2) = ρ * f (E x) + (1 - ρ) * f 0) :
    Calm d den view R (κ * (1 - ρ) ^ l.length) (l.map (fun x => .noise (faults x)) ++ ops) F fs := by
  induction l with
  | nil => rwa [List.length_nil, Rat.pow_zero, Rat.mul_one]
  | cons x l ih =>
    rw [List.length_cons, ← more]
    exact (ih (fun y hy => small y (.tail _ hy)) fun y hy => acts y (.tail _ hy)).drop (small x (.head _)) ρ₀ ρ₁ (acts x (.head _))

theorem unseens (h : Calm d den view R κ ops F fs) (small : ∀ x ∈ l, ((faults x).map Fault.p).sum ≤ den)
    (acts : ∀ x ∈ l, ∀ (f : Nat → Rat), rsum (options (fun n => F (seat d n)) (fun _ => 0) R den (faults x) 1) (fun b => b.1 * f b.2) = f 0) :
    Calm d den view R κ (l.map (fun x => .noise (faults x)) ++ ops) F fs := by
  induction l with
  | nil => exact h
  | cons x l ih => exact (ih (fun y hy => small y (.tail _ hy)) fun y hy => acts y (.tail _ hy)).unseen (small x (.head _)) (acts x (.head _))

theorem keeps (h : Calm d den view R κ ops F fs) {E : α → Nat} {ρ q c : Rat} (c₀ : 0 ≤ c) (q₀ : 0 ≤ q) (q₁ : q ≤ 1)
    (one : c * q ≤ ρ) (other : c * (1 - q) ≤ 1 - ρ)
    (acts : ∀ x ∈ l, ∀ (f : Nat → Rat), rsum (options (fun n => F (seat d n)) (fun _ => 0) R den (faults x) 1) (fun b => b.1 * f b.2) = ρ * f (E x) + (1 - ρ) * f 0)
    (small : ∀ x ∈ l, ((faults x).map Fault.p).sum ≤ den) :
    Calm d den view R (κ * c ^ l.length) (l.map (fun x => .noise (faults x)) ++ ops) F (l.map (fun x => (q, E x)) ++ fs) := by
  induction l with
  | nil => rwa [List.length_nil, Rat.pow_zero, Rat.mul_one]
  | cons x l ih =>
    rw [List.length_cons, ← more]
    exact (ih (fun y hy => acts y (.tail _ hy)) fun y hy => small y (.tail _ hy)).keep (small x (.head _)) c₀ q₀ q₁ one other (acts x (.head _))

theorem keeps3 (h : Calm d den view R κ ops F fs) {A B : α → Nat} {x : Rat} (x₀ : 0 ≤ x) (x₁ : 12 * x ≤ 1)
    (acts : ∀ y ∈ l, ∀ (f : Nat → Rat), rsum (options (fun n => F (seat d n)) (fun _ => 0) R den (faults y) 1) (fun b => b.1 * f b.2) =
      (1 - 3 * x) * f 0 + x * f (A y) + x * f (B y) + x * f (A y ^^^ B y)) (small : ∀ x ∈ l, ((faults x).map Fault.p).sum ≤ den) :
    Calm d den view R (κ * (1 - 4 * x * x) ^ l.length) (l.map (fun y => .noise (faults y)) ++ ops) F
      (l.flatMap (fun y => [(x, A y), (x, B y), (x, A y ^^^ B y)]) ++ fs) := by
  induction l with
  | nil => rwa [List.length_nil, Rat.pow_zero, Rat.mul_one]
  | cons y l ih =>
    rw [List.length_cons, ← more]
    exact (ih (fun z hz => acts z (.tail _ hz)) fun z hz => small z (.tail _ hz)).keep3 (small y (.head _)) x₀ x₁ (acts y (.head _))
end

end Calm

/-! ## The pass through the memory -/

variable {r a b t : Nat}

variable (d r a b) in
abbrev Quietly (κ : Rat) (ops : List Op) (F : Cell → Nat) (fs : List (Rat × Nat)) : Prop :=
  Calm d (15 * b) (memory d r a b).seen (memory d r a b).turns κ ops F fs

/-- An error `Z` flips nothing that is seen. -/
private theorem flipZ_options {p : Nat} {q : Cell} (f : Nat → Rat) :
    rsum (options (fun n => F (seat d n)) (fun _ => 0) R den [⟨p, [], [num d q], []⟩] 1) (fun b => b.1 * f b.2) = f 0 := by
  simp only [options, effect, combine, Nat.xor_zero, rsum_cons, rsum_nil, Rat.add_zero]; grind

variable (d) in
/-- The gates of one round. -/
def gateCount : Nat := (gates d 0).length + (gates d 1).length + (gates d 2).length + (gates d 3).length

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

omit pos small in
private theorem fifteen : ((15 * a : Nat) : Rat) / (15 * b : Nat) = 15 * ((a : Rat) / (15 * b : Nat)) := by
  rw [Rat.natCast_mul 15 a]; have : ((15 : Nat) : Rat) = 15 := rfl
  grind

/-- Preparations and measurements of checks `Z` that do not fail. -/
private theorem quiet_checks (h : Quietly d r a b κ ops F fs) {l : List Cell} (here : ∀ q ∈ l, q.1 ≤ 2 * d) :
    Quietly d r a b (κ * (1 - 15 * (a / (15 * b : Nat))) ^ l.length) (l.map (fun q => .flipX (15 * a) (num d q)) ++ ops) F fs := by
  obtain ⟨x₀, x₁⟩ := unit_bounds pos small
  exact h.drops (faults := fun q => _) (E := F) (fun q _ => by simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]; omega) (by grind) (by grind)
    fun q hq f => by rw [← fifteen]; exact flipX_options (p := 15 * a) (here q hq) f

omit pos in
/-- Nothing is seen of the errors of a check `X` between two rounds. -/
private theorem quiet_phases (h : Quietly d r a b κ ops F fs) (l : List Cell) :
    Quietly d r a b κ (l.map (fun q => .flipZ (15 * a) (num d q)) ++ ops) F fs :=
  h.unseens (faults := fun q => _) (fun q _ => by simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]; omega) fun q _ f => flipZ_options f

/-- The errors of the data qubits in the first and in the last layer. -/
private theorem quiet_ends (h : Quietly d r a b κ ops F fs) :
    Quietly d r a b (κ * (1 - 6 * (a / (15 * b : Nat))) ^ (datas d).length) ((datas d).map (fun q => .flipX (15 * a) (num d q)) ++ ops) F
      ((datas d).map (fun q => (10 * ((a : Rat) / (15 * b : Nat)), F q)) ++ fs) := by
  obtain ⟨x₀, x₁⟩ := unit_bounds pos small
  have := Rat.mul_le_mul_of_nonneg_right x₁ x₀
  have := Rat.mul_nonneg x₀ x₀
  exact h.keeps (l := datas d) (faults := fun q => _) (E := F) (ρ := 15 * (a / (15 * b : Nat))) (q := 10 * (a / (15 * b : Nat))) (c := 1 - 6 * (a / (15 * b : Nat)))
    (by grind) (by grind) (by grind) (by grind) (by grind) (fun q hq f => by rw [← fifteen]; exact flipX_options (p := 15 * a) (right_data hq) f)
    fun q _ => by simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]; omega

/-- The errors of the data qubits between two rounds. -/
private theorem quiet_data (h : Quietly d r a b κ ops F fs) :
    Quietly d r a b κ ((datas d).map (fun q => .depolarize1 (5 * a) (num d q)) ++ ops) F ((datas d).map (fun q => (10 * ((a : Rat) / (15 * b : Nat)), F q)) ++ fs) := by
  obtain ⟨x₀, x₁⟩ := unit_bounds pos small
  have := h.keeps (l := datas d) (faults := fun q => _) (E := F) (ρ := 10 * (a / (15 * b : Nat))) (q := 10 * (a / (15 * b : Nat))) (c := 1)
    (by decide) (by grind) (by grind) (by grind) (by grind) (fun q hq f => by rw [← ten]; exact depolarize1_options (p := 5 * a) (right_data hq) f)
    fun q _ => by simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]; omega
  rwa [one_pow', Rat.mul_one] at this

private theorem quiet_step (hd : 0 < d) {s : Nat} (hs : s < 4) (h : Quietly d r a b κ ops (Memory.flip d r t (s + 1)) fs) :
    Quietly d r a b (κ * (1 - 4 * (4 * (a / (15 * b : Nat))) * (4 * (a / (15 * b : Nat)))) ^ (gates d s).length) (step d a s ++ ops) (Memory.flip d r t s)
      ((stepFlips d t s).map (Entry.flip d r (a / (15 * b : Nat))) ++ fs) := by
  obtain ⟨x₀, x₁⟩ := unit_bounds pos small
  have here : ∀ q ∈ idle d s, q.1 ≤ 2 * d := fun q hq => by
    rcases List.mem_append.1 (List.mem_filter.1 hq).1 with h | h
    · exact (List.mem_append.1 h).elim right_data right_X
    · exact right_Z h
  have single := h.keeps (l := idle d s) (faults := fun q => _) (E := Memory.flip d r t (s + 1)) (ρ := 10 * (a / (15 * b : Nat)))
    (q := 10 * (a / (15 * b : Nat))) (c := 1)
    (by decide) (by grind) (by grind) (by grind) (by grind) (fun q hq f => by rw [← ten]; exact depolarize1_options (p := 5 * a) (here q hq) f)
    fun q _ => by simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]; omega
  rw [one_pow', Rat.mul_one] at single
  have double := single.keeps3 (l := gates d s) (faults := fun g => _) (A := fun g => Memory.flip d r t (s + 1) g.1)
    (B := fun g => Memory.flip d r t (s + 1) g.2) (x := 4 * (a / (15 * b : Nat)))
    (by grind) (by grind) (fun g hg f => depolarize2_options (p := a) (gates_here g hg).1 (gates_here g hg).2 f)
    fun q _ => by simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]; omega
  have turned := (Calm.through _ _).step hd hs double
  rw [step, List.append_assoc, List.append_assoc]
  refine (congrArg (Quietly d r a b _ _ _) ?_).mp turned
  rw [stepFlips, List.map_append, List.map_map, List.map_flatMap, List.append_assoc]
  congr 1
  rw [List.flatMap, List.flatMap]
  refine congrArg List.flatten (List.map_congr_left fun g hg => ?_)
  simp only [List.map_cons, List.map_nil, Entry.flip]
  rw [← flip_on hs g hg]; rfl

private theorem quiet_round (hd : 0 < d) (h : Quietly d r a b κ ops (Memory.flip d r t 4) fs) :
    Quietly d r a b (κ * (1 - 4 * (4 * (a / (15 * b : Nat))) * (4 * (a / (15 * b : Nat)))) ^ gateCount d)
      (step d a 0 ++ (step d a 1 ++ (step d a 2 ++ (step d a 3 ++ ops)))) (Memory.flip d r t 0) ((roundFlips d t).map (Entry.flip d r (a / (15 * b : Nat))) ++ fs) := by
  have := quiet_step pos small hd (s := 0) (by omega) (quiet_step pos small hd (s := 1) (by omega) (quiet_step pos small hd (s := 2) (by omega)
    (quiet_step pos small hd (s := 3) (by omega) h)))
  rw [Rat.mul_assoc, Rat.mul_assoc, Rat.mul_assoc, ← pow_add, ← pow_add, ← pow_add] at this
  rw [gateCount, show (gates d 0).length + (gates d 1).length + (gates d 2).length + (gates d 3).length =
    (gates d 3).length + ((gates d 2).length + ((gates d 1).length + (gates d 0).length)) by omega]
  simpa only [roundFlips, List.map_append, List.append_assoc] using this

omit pos small in
/-- The flips of the data qubits in one layer. -/
private theorem data_layer (u : Nat) {G : Cell → Nat} (h : ∀ q ∈ datas d, G q = Memory.flip d r u 0 q) :
    (datas d).map (fun q => (10 * ((a : Rat) / (15 * b : Nat)), G q)) = (dataFlips d u).map (Entry.flip d r (a / (15 * b : Nat))) := by
  rw [dataFlips, List.map_map]
  exact List.map_congr_left fun q hq => by rw [h q hq]; rfl

private theorem quiet_finish (odd : d % 2 = 1) (ht : t + 1 = r) :
    Quietly d r a b ((1 - 6 * (a / (15 * b : Nat))) ^ (datas d).length * (1 - 15 * (a / (15 * b : Nat))) ^ (checksZ d).length)
      (finish d a t) (Memory.flip d r t 4) ((dataFlips d (t + 1)).map (Entry.flip d r (a / (15 * b : Nat)))) := by
  have nothing : Quietly d r a b 1 [] (fun _ => 0) [] := .nil (memory d r a b).seen_views
  have data := quiet_ends pos small ((Calm.through _ _).finishZ odd ht nothing)
  have := quiet_phases small ((Calm.through _ _).finishX (t := t) odd (quiet_checks pos small data (l := checksZ d) fun q hq => right_Z hq)) (checksX d)
  rw [data_layer (t + 1) fun q hq => flip_next fun z => not_data_Z z (mem_datas.1 hq), Rat.one_mul, List.append_nil] at this
  rw [finish, List.map_append, List.append_assoc]
  exact this

private theorem quiet_between (odd : d % 2 = 1) (ht : t + 1 < r) (h : Quietly d r a b κ ops (Memory.flip d r (t + 1) 0) fs) :
    Quietly d r a b (κ * (1 - 15 * (a / (15 * b : Nat))) ^ (2 * (checksZ d).length)) (between d a t ++ ops) (Memory.flip d r t 4)
      ((dataFlips d (t + 1)).map (Entry.flip d r (a / (15 * b : Nat))) ++ fs) := by
  have data := quiet_data pos small h
  have results := (Calm.through _ _).betweenZ odd (show t < r by omega) (quiet_checks pos small data (l := checksZ d) fun q hq => right_Z hq)
  have turned := (Calm.through _ _).betweenX (t := t) odd (quiet_phases small (quiet_checks pos small results (l := checksZ d) fun q hq => right_Z hq) (checksX d))
  have := quiet_phases small turned (checksX d)
  rw [data_layer (t + 1) fun q _ => rfl, Rat.mul_assoc, ← pow_add, ← Nat.two_mul] at this
  simp only [between, List.append_assoc]
  exact this

variable (d a b) in
/-- **How likely it is that nothing else happens**: `n + 1` rounds with the data qubits after them. -/
private def calm (n : Nat) : Rat :=
  (1 - 4 * (4 * (a / (15 * b : Nat))) * (4 * (a / (15 * b : Nat)))) ^ (gateCount d * (n + 1)) * (1 - 15 * (a / (15 * b : Nat))) ^ ((checksZ d).length * (2 * n + 1)) *
    (1 - 6 * (a / (15 * b : Nat))) ^ (datas d).length

private theorem quiet_rounds (odd : d % 2 = 1) (n : Nat) : ∀ t, t + n + 1 = r → Quietly d r a b (calm d a b n) (rounds d a t n) (Memory.flip d r t 0)
    ((roundFlips d t ++ flipsFrom d (t + 1) n).map (Entry.flip d r (a / (15 * b : Nat)))) := by
  induction n with
  | zero =>
    intro t ht
    have := quiet_round pos small (d := d) (by omega) (quiet_finish pos small odd ht)
    rw [show _ * _ * _ = calm d a b 0 by simp only [calm, Nat.zero_add, Nat.mul_one, Nat.mul_zero]; grind] at this
    simpa only [List.map_append, flipsFrom, rounds] using this
  | succ n ih =>
    intro t ht
    have := quiet_round pos small (d := d) (by omega) (quiet_between pos small odd (by omega) (ih (t + 1) (by omega)))
    rw [show _ * _ * _ = calm d a b (n + 1) by
      simp only [calm]
      rw [Nat.mul_succ (gateCount d) (n + 1), show (checksZ d).length * (2 * (n + 1) + 1) = (checksZ d).length * (2 * n + 1) + 2 * (checksZ d).length by
        rw [show 2 * (n + 1) + 1 = 2 * n + 1 + 2 by omega, Nat.mul_add]; omega, pow_add, pow_add]
      grind] at this
    simpa only [List.map_append, flipsFrom, rounds, List.append_assoc] using this

/-- **At least so likely**: whatever is asked of what is seen of the errors, the flips `flipsFrom d 0 r` alone make it, and nothing else happens. -/
theorem memory_calm (odd : d % 2 = 1) (hr : 1 ≤ r) {A : Nat → Prop} :
    (1 - 4 * (4 * (a / (15 * b : Nat))) * (4 * (a / (15 * b : Nat)))) ^ (gateCount d * r) * (1 - 15 * (a / (15 * b : Nat))) ^ (2 * (checksZ d).length * r) *
      (1 - 6 * (a / (15 * b : Nat))) ^ (2 * (datas d).length) * flipping ((flipsFrom d 0 r).map (Entry.flip d r (a / (15 * b : Nat)))) (fun v => ind (A v)) ≤
        outcome (memory d r a b).den (fun s => ind (A ((memory d r a b).seen s.m))) (memory d r a b).ops .none := by
  obtain ⟨n, rfl⟩ : ∃ n, r = n + 1 := ⟨r - 1, by omega⟩
  have all := quiet_rounds (r := n + 1) pos small odd n 0 (by omega)
  have checks := (Calm.through _ _).startX (quiet_phases small ((Calm.through _ _).startZ (quiet_checks pos small all (l := checksZ d) fun q hq => right_Z hq)) (checksX d))
  have data := (Calm.through _ _).startData (quiet_ends pos small checks)
  rw [data_layer 0 (G := flipData d (n + 1)) fun q hq => if_neg fun z => not_data_Z z (mem_datas.1 hq)] at data
  have := data.least (fun v => ind (A v)) (fun _ => ind_nonneg _) .none
  have zero : (memory d (n + 1) a b).seen PauliFrame.none.m = 0 := (memory d (n + 1) a b).seen_none
  simp only [Sweep.finish_none, zero, Nat.zero_xor] at this
  simp only [memory, start, List.append_assoc, flipsFrom, List.map_append, Nat.zero_add, Nat.add_sub_cancel] at this ⊢
  refine Rat.le_trans (le_of_same ?_) this
  congr 1
  simp only [calm]
  rw [show 2 * (checksZ d).length * (n + 1) = (checksZ d).length * (2 * n + 1) + (checksZ d).length by grind, Nat.two_mul (datas d).length, pow_add, pow_add]
  grind
end
end LerProof.Memory
