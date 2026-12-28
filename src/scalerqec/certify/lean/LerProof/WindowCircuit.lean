import LerProof.Window
import LerProof.Track
/-!
# The law of a circuit, as draws

`Circuit.ler` goes through the operations of a circuit and, at each noisy operation, adds up the cases "no fault" and "fault
`k`".  This file writes the same number as an expected value over draws (`Draw.law`):

* the noisy operations are numbered from the end of the circuit, so that the last one has the number `0`;
* `Draw.expect den cs F o` is the expected value of `F` if the operations with the numerators `cs` choose their outcomes
  independently, and it is a law in the sense of `Draws` with the probabilities `Draw.chance den cs` (`Draw.expect_draws`);
* what is seen at the end of a run is the XOR of what the chosen faults flip (`Draw.sight`, `Draw.effect`), where the effect
  of a fault is what is seen at the end if it is the only one.

`view` is any way to look at the measurement results that turns an inverted result into an XOR (`Track.Views`), such as the
set of all detectors and observables that are flipped.
-/
namespace LerProof
open DecoderProof
open Sweep (finish finish_none)

namespace Draw

/-- No fault at all. -/
def zero : Draw := fun _ => 0

theorem set_comm (o : Draw) {i j : Nat} (ne : i ≠ j) (a b : Nat) : (o.set i a).set j b = (o.set j b).set i a := by
  funext x; simp only [set]; by_cases e : x = j <;> by_cases e' : x = i <;> simp_all

/-! ## Independent operations -/

/-- The number of noisy operations. -/
def count : List Op → Nat
  | [] => 0
  | .noise _ :: ops => count ops + 1
  | _ :: ops => count ops

/-- The numerators of the fault probabilities, for each noisy operation. -/
def nums : List Op → List (List Nat)
  | [] => []
  | .noise l :: ops => l.map Fault.p :: nums ops
  | _ :: ops => nums ops

theorem nums_length (ops : List Op) : (nums ops).length = count ops := by
  induction ops with
  | nil => rfl
  | cons op ops ih => cases op <;> simp only [nums, count, List.length_cons, ih]

/-- Expected value of `F` after operation number `n` has chosen: the fault with number `k` and the following ones have the
numerators `ps`, and `rest` is the probability of all other cases. -/
def oneDraw (den n : Nat) (F : Draw → Rat) (o : Draw) : List Nat → Nat → Rat → Rat
  | [], _, rest => rest * F o
  | p :: ps, k, rest => (p : Rat) / den * F (o.set n (k + 1)) + oneDraw den n F o ps (k + 1) (rest - (p : Rat) / den)

/-- Expected value of `F` if the operations with the numerators `cs` choose their outcomes, starting from the draw `o`.  The
first operation of the list has the largest number. -/
def expect (den : Nat) : List (List Nat) → (Draw → Rat) → Draw → Rat
  | [], F, o => F o
  | c :: cs, F, o => oneDraw den cs.length (fun o => expect den cs F o) o c 0 1

/-- The probability of outcome `k`, as `oneDraw` goes through the faults. -/
def chanceOf (den : Nat) : List Nat → Nat → Rat → Nat → Rat
  | [], _, rest, k => if k = 0 then rest else 0
  | p :: ps, i, rest, k => (if k = i + 1 then (p : Rat) / den else 0) + chanceOf den ps (i + 1) (rest - (p : Rat) / den) k

/-- The probability that operation `j` has the outcome `k`. -/
def chance (den : Nat) : List (List Nat) → Nat → Nat → Rat
  | [], _, k => if k = 0 then 1 else 0
  | c :: cs, j, k => if j = cs.length then chanceOf den c 0 1 k else chance den cs j k

section
variable {den : Nat}

private theorem ratio_nonneg' (p : Nat) : 0 ≤ (p : Rat) / den := ratio_nonneg p den

private theorem sum_div (p : Nat) (ps : List Nat) :
    (((p :: ps).sum : Nat) : Rat) / den = (p : Rat) / den + ((ps.sum : Nat) : Rat) / den := by
  rw [List.sum_cons, Rat.natCast_add]; grind

private theorem oneDraw_mono {n : Nat} {F G : Draw → Rat} (o : Draw) (hF : F o ≤ G o)
    (hs : ∀ v, F (o.set n v) ≤ G (o.set n v)) {ps : List Nat} (k : Nat) {rest : Rat}
    (h : ((ps.sum : Nat) : Rat) / den ≤ rest) : oneDraw den n F o ps k rest ≤ oneDraw den n G o ps k rest := by
  induction ps generalizing k rest with
  | nil =>
    have : (0 : Rat) ≤ rest := Rat.le_trans (ratio_nonneg' 0) h
    exact Rat.mul_le_mul_of_nonneg_left hF this
  | cons p ps ih =>
    have now := Rat.mul_le_mul_of_nonneg_left (hs (k + 1)) (ratio_nonneg' (den := den) p)
    have later := ih (k + 1) (rest := rest - (p : Rat) / den) (by rw [sum_div] at h; grind)
    simp only [oneDraw]; grind

private theorem oneDraw_congr {n : Nat} {F G : Draw → Rat} (o : Draw) (hF : F o = G o)
    (hs : ∀ v, F (o.set n v) = G (o.set n v)) (ps : List Nat) (k : Nat) (rest : Rat) :
    oneDraw den n F o ps k rest = oneDraw den n G o ps k rest := by
  induction ps generalizing k rest with
  | nil => simp only [oneDraw, hF]
  | cons p ps ih => simp only [oneDraw, hs, ih]

private theorem oneDraw_add (n : Nat) (F G : Draw → Rat) (o : Draw) (ps : List Nat) (k : Nat) (rest : Rat) :
    oneDraw den n (fun o => F o + G o) o ps k rest = oneDraw den n F o ps k rest + oneDraw den n G o ps k rest := by
  induction ps generalizing k rest with
  | nil => simp only [oneDraw]; grind
  | cons p ps ih => simp only [oneDraw, ih]; grind

private theorem oneDraw_mul (n : Nat) (c : Rat) (F : Draw → Rat) (o : Draw) (ps : List Nat) (k : Nat) (rest : Rat) :
    oneDraw den n (fun o => c * F o) o ps k rest = c * oneDraw den n F o ps k rest := by
  induction ps generalizing k rest with
  | nil => simp only [oneDraw]; grind
  | cons p ps ih => simp only [oneDraw, ih]; grind

/-- A quantity that does not look at the operation is not changed by its choice. -/
private theorem oneDraw_skip {n : Nat} {F : Draw → Rat} (o : Draw) (hF : ∀ v, F (o.set n v) = F o) (ps : List Nat) (k : Nat)
    (rest : Rat) : oneDraw den n F o ps k rest = rest * F o := by
  induction ps generalizing k rest with
  | nil => rfl
  | cons p ps ih => simp only [oneDraw, ih, hF]; grind

/-- The operation has the outcome `c`, next to a quantity that does not look at it. -/
private theorem oneDraw_shows {n : Nat} {H : Draw → Rat} (o : Draw) (hH : ∀ v, H (o.set n v) = H o) (start : o n = 0)
    (c : Nat) (ps : List Nat) (k : Nat) (rest : Rat) :
    oneDraw den n (fun o => shows n c o * H o) o ps k rest = chanceOf den ps k rest c * H o := by
  induction ps generalizing k rest with
  | nil =>
    simp only [oneDraw, chanceOf, shows, start]
    by_cases e : c = 0
    · subst e; simp
    · rw [if_neg e, if_neg fun x => e x.symm]; grind
  | cons p ps ih =>
    have at_set : shows n c (o.set n (k + 1)) = if c = k + 1 then 1 else 0 := by
      simp only [shows, Draw.set_at]
      by_cases e : c = k + 1
      · rw [if_pos e, if_pos e.symm]
      · rw [if_neg e, if_neg fun x => e x.symm]
    simp only [oneDraw, chanceOf, ih, hH, at_set]
    by_cases e : c = k + 1
    · simp only [if_pos e]; grind
    · simp only [if_neg e]; grind

/-! ## The expected value is a law -/

theorem expect_mono {cs : List (List Nat)} (pos : 0 < den) (proper : ∀ c ∈ cs, c.sum ≤ den) {F G : Draw → Rat}
    (hF : ∀ o, F o ≤ G o) (o : Draw) : expect den cs F o ≤ expect den cs G o := by
  induction cs generalizing o with
  | nil => exact hF o
  | cons c cs ih =>
    obtain ⟨hc, hs⟩ := List.forall_mem_cons.1 proper
    exact oneDraw_mono o (ih hs o) (fun v => ih hs _) 0 (ratio_unit pos hc).2

theorem expect_add (cs : List (List Nat)) (F G : Draw → Rat) (o : Draw) :
    expect den cs (fun o => F o + G o) o = expect den cs F o + expect den cs G o := by
  induction cs generalizing o with
  | nil => rfl
  | cons c cs ih => simp only [expect, funext ih, oneDraw_add]

theorem expect_mul (cs : List (List Nat)) (c : Rat) (F : Draw → Rat) (o : Draw) :
    expect den cs (fun o => c * F o) o = c * expect den cs F o := by
  induction cs generalizing o with
  | nil => rfl
  | cons a cs ih => simp only [expect, funext ih, oneDraw_mul]

/-- The operations do not change the outcome of an operation with a larger number. -/
theorem expect_congr {cs : List (List Nat)} {F G : Draw → Rat} (o : Draw)
    (h : ∀ u : Draw, (∀ i, cs.length ≤ i → u i = o i) → F u = G u) : expect den cs F o = expect den cs G o := by
  induction cs generalizing o with
  | nil => exact h o fun _ _ => rfl
  | cons c cs ih =>
    refine oneDraw_congr o (ih o fun u hu => h u fun i hi => hu i (Nat.le_of_succ_le hi)) (fun v => ?_) c 0 1
    refine ih _ fun u hu => h u fun i hi => ?_
    rw [hu i (Nat.le_of_succ_le hi), Draw.set_other _ (Nat.ne_of_gt hi)]

/-- A quantity that does not look at operation `j` has an expected value that does not depend on it either. -/
theorem expect_skips {cs : List (List Nat)} {F : Draw → Rat} {j : Nat} (hF : Skips F j) (o : Draw) (v : Nat) :
    expect den cs F (o.set j v) = expect den cs F o := by
  induction cs generalizing o with
  | nil => exact hF o v
  | cons c cs ih =>
    show oneDraw den cs.length (fun o => expect den cs F o) (o.set j v) c 0 1
      = oneDraw den cs.length (fun o => expect den cs F o) o c 0 1
    by_cases e : j = cs.length
    · subst e
      have gen (ps : List Nat) (k : Nat) (rest : Rat) :
          oneDraw den cs.length (fun o => expect den cs F o) (o.set cs.length v) ps k rest
            = oneDraw den cs.length (fun o => expect den cs F o) o ps k rest := by
        induction ps generalizing k rest with
        | nil => simp only [oneDraw, ih]
        | cons p ps more => simp only [oneDraw, Draw.set_set, more]
      exact gen c 0 1
    · have gen (ps : List Nat) (k : Nat) (rest : Rat) :
          oneDraw den cs.length (fun o => expect den cs F o) (o.set j v) ps k rest
            = oneDraw den cs.length (fun o => expect den cs F o) o ps k rest := by
        induction ps generalizing k rest with
        | nil => simp only [oneDraw, ih]
        | cons p ps more => simp only [oneDraw, Draw.set_comm o e, ih, more]
      exact gen c 0 1

/-- An operation with a larger number keeps its outcome. -/
private theorem expect_above {cs : List (List Nat)} {j : Nat} (hj : cs.length ≤ j) (c : Nat) (G : Draw → Rat) (o : Draw) :
    expect den cs (fun o => shows j c o * G o) o = shows j c o * expect den cs G o := by
  have := expect_congr (den := den) (cs := cs) (F := fun u => shows j c u * G u) (G := fun u => shows j c o * G u) o
    fun u hu => by show shows j c u * G u = shows j c o * G u; rw [shows, shows, hu j hj]
  rw [this, expect_mul]

/-- **Independence.**  Operation `j` has the outcome `c` with its probability, next to a quantity that does not look at it. -/
theorem expect_indep (cs : List (List Nat)) (j c : Nat) {G : Draw → Rat} (hG : Skips G j) (o : Draw) (start : o j = 0) :
    expect den cs (fun o => shows j c o * G o) o = chance den cs j c * expect den cs G o := by
  induction cs generalizing o with
  | nil =>
    simp only [expect, chance, shows, start]
    by_cases e : c = 0
    · subst e; simp
    · rw [if_neg e, if_neg fun x => e x.symm]
  | cons a cs ih =>
    simp only [expect, chance]
    by_cases e : j = cs.length
    · subst e
      rw [if_pos rfl]
      have inner : (fun o => expect den cs (fun o => shows cs.length c o * G o) o)
          = fun o => shows cs.length c o * expect den cs G o := funext fun o => expect_above (Nat.le_refl _) c G o
      rw [inner, oneDraw_shows o (fun v => expect_skips hG o v) start, oneDraw_skip o (fun v => expect_skips hG o v)]
      grind
    · rw [if_neg e]
      have same := oneDraw_congr (den := den) (n := cs.length) (F := fun o => expect den cs (fun o => shows j c o * G o) o)
        (G := fun o => chance den cs j c * expect den cs G o) o (ih o start)
        (fun v => ih _ (by rw [Draw.set_other _ e]; exact start)) a 0 1
      rw [same, oneDraw_mul]

theorem expect_const (cs : List (List Nat)) (c : Rat) (o : Draw) : expect den cs (fun _ => c) o = c := by
  induction cs generalizing o with
  | nil => rfl
  | cons a cs ih => simp only [expect, funext ih]; rw [oneDraw_skip o fun _ => rfl, Rat.one_mul]

/-- **The noisy operations choose independently.**  The expected value over the choices of operations whose faults have at
most the total probability one is a law of draws. -/
theorem expect_draws {cs : List (List Nat)} (pos : 0 < den) (proper : ∀ c ∈ cs, c.sum ≤ den) :
    Draws (fun F => expect den cs F zero) (chance den cs) where
  mono hF := expect_mono pos proper hF zero
  add F G := expect_add cs F G zero
  mul c F := expect_mul cs c F zero
  one := expect_const cs 1 zero
  indep j c _ hG := expect_indep cs j c hG zero rfl

/-- The probability of no fault. -/
theorem chanceOf_zero (ps : List Nat) (i : Nat) (rest : Rat) :
    chanceOf den ps i rest 0 = rest - ((ps.sum : Nat) : Rat) / den := by
  induction ps generalizing i rest with
  | nil => simp only [chanceOf, List.sum_nil]; rw [show ((0 : Nat) : Rat) = 0 from rfl, Rat.div_def]; grind
  | cons p ps ih => rw [chanceOf, ih, sum_div, if_neg (Nat.succ_ne_zero i).symm]; grind

/-- The probability of fault `k`. -/
theorem chanceOf_succ (ps : List Nat) (i : Nat) (rest : Rat) (k : Nat) :
    chanceOf den ps i rest (i + k + 1) = ((ps.getD k 0 : Nat) : Rat) / den := by
  induction ps generalizing i rest k with
  | nil => simp only [chanceOf, List.getD_nil]; rw [show ((0 : Nat) : Rat) = 0 from rfl, Rat.div_def]; grind
  | cons p ps ih =>
    rw [chanceOf]
    cases k with
    | zero =>
      have none : chanceOf den ps (i + 1) (rest - (p : Rat) / den) (i + 0 + 1) = 0 := by
        clear ih
        generalize rest - (p : Rat) / den = r
        have gen (ps : List Nat) (m : Nat) (r : Rat) (c : Nat) (hc : 0 < c) (hm : c ≤ m) : chanceOf den ps m r c = 0 := by
          induction ps generalizing m r with
          | nil => rw [chanceOf, if_neg (by omega)]
          | cons q ps more => rw [chanceOf, if_neg (by omega), more (m + 1) _ (by omega), Rat.add_zero]
        exact gen ps (i + 1) r (i + 0 + 1) (by omega) (by omega)
      rw [none, if_pos rfl, Rat.add_zero]; rfl
    | succ k =>
      rw [if_neg (by omega), show i + (k + 1) + 1 = (i + 1) + k + 1 by omega, ih, Rat.zero_add]; rfl

end

/-! ## What is seen -/

section
variable (view : (Nat → Bool) → Nat)

/-- What outcome `k` of an operation with the faults `l` changes in what is seen, if the operations `ops` follow. -/
def flipOf (ops : List Op) (l : List Fault) : Nat → Nat
  | 0 => 0
  | k + 1 => match l[k]? with
    | some a => view (finish ops (PauliFrame.none.hit a)).m
    | none => 0

/-- **What a fault flips**: outcome `k` of the noisy operation with number `j`, counted from the end, changes this in what
is seen at the end. -/
def effect : List Op → Nat → Nat → Nat
  | [], _, _ => 0
  | .noise l :: ops, j, k => if j = count ops then flipOf view ops l k else effect ops j k
  | _ :: ops, j, k => effect ops j k

/-- What is seen at the end of the run with the draw `o`. -/
def sight : List Op → Draw → Nat
  | [], _ => 0
  | .noise l :: ops, o => flipOf view ops l (o (count ops)) ^^^ sight ops o
  | _ :: ops, o => sight ops o

variable {view}

theorem effect_zero (ops : List Op) (j : Nat) : effect view ops j 0 = 0 := by
  induction ops with
  | nil => rfl
  | cons op ops ih =>
    cases op <;> simp only [effect, ih]
    split <;> rfl

/-- Only the noisy operations of the circuit are looked at. -/
theorem sight_set_high {ops : List Op} {j : Nat} (hj : count ops ≤ j) (o : Draw) (v : Nat) :
    sight view ops (o.set j v) = sight view ops o := by
  induction ops with
  | nil => rfl
  | cons op ops ih =>
    cases op with
    | noise l =>
      have lt : count ops < j := hj
      simp only [sight, ih (Nat.le_of_lt lt), Draw.set_other o (Nat.ne_of_lt lt)]
    | _ => exact ih hj

/-- **What is seen is the XOR of what the faults flip.**  Here for one operation: its fault adds its effect. -/
theorem sight_set (ops : List Op) (o : Draw) (j : Nat) :
    sight view ops o = sight view ops (o.set j 0) ^^^ effect view ops j (o j) := by
  induction ops with
  | nil => exact (Nat.xor_zero _).symm
  | cons op ops ih =>
    cases op with
    | noise l =>
      simp only [sight, effect]
      by_cases e : j = count ops
      · subst e
        rw [if_pos rfl, Draw.set_at, sight_set_high (Nat.le_refl _)]
        simp only [flipOf, Nat.zero_xor]
        exact Nat.xor_comm _ _
      · rw [if_neg e, Draw.set_other o (Ne.symm e), ih, Nat.xor_assoc]
    | _ => exact ih

/-- XOR of the effects of the outcomes that the operations of `Γ` have. -/
def effects (view : (Nat → Bool) → Nat) (ops : List Op) (o : Draw) : List Nat → Nat
  | [] => 0
  | j :: Γ => effect view ops j (o j) ^^^ effects view ops o Γ

/-- The faults of several operations add their effects. -/
theorem sight_clear (ops : List Op) (o : Draw) {Γ : List Nat} (nodup : Γ.Nodup) :
    sight view ops o = sight view ops (o.clear Γ) ^^^ effects view ops o Γ := by
  induction Γ with
  | nil =>
    have : o.clear [] = o := funext fun i => by simp [Draw.clear]
    rw [this, effects, Nat.xor_zero]
  | cons j Γ ih =>
    obtain ⟨hj, nodup⟩ := List.nodup_cons.1 nodup
    have here := sight_set (view := view) ops (o.clear Γ) j
    have same : o.clear Γ j = o j := by simp [Draw.clear, hj]
    rw [ih nodup, Draw.clear_cons, here, same, effects, Nat.xor_assoc]

/-! ## The circuit and its law -/

variable {R : Nat → Nat}

/-- What is seen at the end is linear in the faults. -/
private theorem tracks (hv : Track.Views R view) (ops : List Op) :
    ∃ X Z, Track.Tracks (fun s => view (finish ops s).m) X Z R := by
  induction ops with
  | nil => exact ⟨fun _ => 0, fun _ => 0, fun _ _ => (Nat.xor_zero _).symm, fun _ _ => (Nat.xor_zero _).symm, fun s => hv s.m⟩
  | cons op ops ih =>
    obtain ⟨X, Z, h⟩ := ih
    exact ⟨_, _, h.before op⟩

/-- A fault changes what is seen by its effect, whatever else has happened. -/
theorem view_hit (hv : Track.Views R view) (start : view (fun _ => false) = 0) (ops : List Op) (s : PauliFrame)
    (a : Fault) : view (finish ops (s.hit a)).m = view (finish ops s).m ^^^ view (finish ops (PauliFrame.none.hit a)).m := by
  obtain ⟨X, Z, h⟩ := tracks hv ops
  have one := h.hit s a
  have two := h.hit .none a
  have none : view (finish ops PauliFrame.none).m = 0 := by rw [finish_none]; exact start
  simp only [none, Nat.zero_xor] at two
  rw [one, two]

/-- One noisy operation: the cases of `oneOf` are the cases of `oneDraw`. -/
private theorem oneOf_eq {den n : Nat} {φ : PauliFrame → Rat} {Φ : Draw → Rat} {s : PauliFrame} {o : Draw} (l : List Fault)
    (k : Nat) (rest : Rat) (none : φ s = Φ o)
    (some : ∀ i a, l[i]? = some a → φ (s.hit a) = Φ (o.set n (k + i + 1))) :
    oneOf den φ s l rest = oneDraw den n Φ o (l.map Fault.p) k rest := by
  induction l generalizing k rest with
  | nil => simp only [oneOf, List.map_nil, oneDraw, none]
  | cons a l ih =>
    have first := some 0 a rfl
    rw [List.map_cons, oneOf, oneDraw, first, ih (k + 1) _ fun i b hb => by
      have := some (i + 1) b (by simpa using hb)
      rwa [show k + (i + 1) + 1 = k + 1 + i + 1 by omega] at this]

/-- **The law of a circuit.**  The expected value of a quantity that is read from what is seen at the end is its expected
value over the draws of the noisy operations.  The start may be any frame `s` and any draw without faults of these operations. -/
theorem law_from (hv : Track.Views R view) (start : view (fun _ => false) = 0) (den : Nat) (g : Nat → Rat) (ops : List Op)
    (s : PauliFrame) (o : Draw) (ho : ∀ j < count ops, o j = 0) :
    outcome den (fun s => g (view s.m)) ops s
      = expect den (nums ops) (fun u => g (view (finish ops s).m ^^^ sight view ops u)) o := by
  induction ops generalizing s o g with
  | nil => simp only [outcome, nums, expect, sight, Nat.xor_zero]; rfl
  | cons op ops ih =>
    cases op with
    | noise l =>
      have fin (s : PauliFrame) : finish (.noise l :: ops) s = finish ops s := rfl
      simp only [outcome, nums, expect, nums_length, fin]
      refine oneOf_eq l 0 1 ?_ fun i a ha => ?_
      · rw [ih g s o fun j hj => ho j (Nat.lt_succ_of_lt hj)]
        refine expect_congr o fun u hu => ?_
        have : u (count ops) = 0 := by rw [hu _ (by rw [nums_length]; exact Nat.le_refl _)]; exact ho _ (Nat.lt_succ_self _)
        simp only [sight, this, flipOf, Nat.zero_xor]
      · rw [ih g (s.hit a) (o.set (count ops) (0 + i + 1)) fun j hj => by
          rw [Draw.set_other _ (Nat.ne_of_lt hj)]; exact ho j (Nat.lt_succ_of_lt hj)]
        refine expect_congr _ fun u hu => ?_
        have : u (count ops) = i + 1 := by
          rw [hu _ (by rw [nums_length]; exact Nat.le_refl _), Draw.set_at]; omega
        simp only [sight, this, flipOf, ha, view_hit hv start ops s a, Nat.xor_assoc]
    | _ => exact ih g _ o ho

/-- **The law of a circuit**, from its start. -/
theorem law (hv : Track.Views R view) (start : view (fun _ => false) = 0) (den : Nat) (g : Nat → Rat) (ops : List Op) :
    outcome den (fun s => g (view s.m)) ops PauliFrame.none = expect den (nums ops) (fun u => g (sight view ops u)) zero := by
  rw [law_from hv start den g ops .none zero fun _ _ => rfl, finish_none]
  have : view PauliFrame.none.m = 0 := start
  simp only [this, Nat.zero_xor]

end

/-- The faults of each noisy operation have at most the total probability one. -/
theorem nums_proper {den : Nat} {ops : List Op} (h : ∀ l, Op.noise l ∈ ops → (l.map Fault.p).sum ≤ den) :
    ∀ c ∈ nums ops, c.sum ≤ den := by
  induction ops with
  | nil => exact nofun
  | cons op ops ih =>
    have rest := ih fun l hl => h l (List.mem_cons_of_mem _ hl)
    cases op with
    | noise l => exact List.forall_mem_cons.2 ⟨h l List.mem_cons_self, rest⟩
    | _ => exact rest

end Draw
end LerProof
