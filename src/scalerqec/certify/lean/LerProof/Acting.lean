import LerProof.SoundSymptoms
import LerProof.DrawnCircuit
/-!
# The noisy operations of a circuit, as a definite list

`Symptoms C dets obs price` says that *there are* channels which act like the noise of the circuit `C`.  A law of draws
that is built on such channels says little about the circuit as long as nobody knows which channels they are.  Here they
are known.

* `Acting C dets obs price cs` says of a given list `cs` of channels what `Symptoms` says of some list: the faults of one
  operation exclude each other, the faults behind symptom `i` have a total probability of at most `price i`, and an event
  of the circuit is at most as likely as the choices of symptoms that show it.  Then the circuit ends with a syndrome and
  observables exactly as often as the channels leave the symptoms that show them (`Acting.event_eq`, `Acting.ler_eq`).
  Everything that is proved about draws holds **for every such list**.
* `Circuit.symptomChannels C G` is a definition: one channel for each noisy operation of `C`, in the order of the circuit;
  one option for each fault of the operation, with the probability of the fault; and the option is marked with the number
  of the symptom in `G` that flips the detectors and observables which this fault alone inverts, or with nothing if there
  is none.
* `Sweep.acting`: if the kernel has accepted the backward pass for the symptoms `G` of `C`, and no symptom of the list
  flips nothing and no two flip the same (`Graph.apartOk`, a test for the kernel), then `C.symptomChannels G` is such a
  list, with the prices of the pass.  So a law of draws can name its channels.
-/
namespace LerProof
open DecoderProof

/-- **The channels `cs` act like the noise of the circuit**, seen from its symptoms: symptom `i` flips the detectors
`dets[i]` and the observables `obs[i]`.  The faults of one channel exclude each other, the options that are marked with
symptom `i` have a total probability of at most `price i`, and an event of the circuit is at most as likely as the choices
of symptoms that show it. -/
abbrev Acting (C : Circuit) (dets obs : List Nat) (price : Nat → Rat) (cs : List Channel) : Prop :=
  Track.Coupled C (fun s l y => s = pick dets y ∧ l = pick obs y) price cs

/-- The channels of `Symptoms` are such a list.  Only here nobody knows which they are. -/
theorem Symptoms.acting {C : Circuit} {dets obs : List Nat} {price : Nat → Rat} (h : Symptoms C dets obs price) :
    Acting C dets obs price h.channels := ⟨h.proper, h.exclusive, h.priced, h.event_le⟩

namespace Acting
open Chance Drawn
variable {C : Circuit} {dets obs : List Nat} {price : Nat → Rat} {cs : List Channel} (h : Acting C dets obs price cs)
include h

/-- Channels that are known are channels that exist. -/
theorem symptoms : Symptoms C dets obs price := ⟨h.proper, cs, h.exclusive, h.priced, h.event_le⟩

theorem price_nonneg (i : Nat) : 0 ≤ price i := Rat.le_trans (ratio_nonneg _ _) (h.priced i)

/-- The numbers of operations that have left each symptom have a law. -/
theorem law : (Drawn.noise C.den cs).Proper := noise_proper h.exclusive

/-- **The channels determine what happens.**  The circuit ends with a syndrome and observables in `A` exactly as often as
the channels leave symptoms that show a syndrome and observables in `A`. -/
theorem event_eq (A : Nat → Nat → Prop) :
    C.expect (fun s l => ind (A s l)) = (Drawn.noise C.den cs).Pr fun n => A (pick dets n.odd) (pick obs n.odd) := by
  have turn (B : Choice → Prop) : flipped C.den (fun y => ind (B y)) cs quiet = (Drawn.noise C.den cs).Pr fun n => B n.odd :=
    (noise_odd C.den (fun y => ind (B y)) cs).symm
  have upper := h.event_le (A := A) (B := fun y => A (pick dets y) (pick obs y)) fun s l y shows a => shows.1 ▸ shows.2 ▸ a
  have lower := h.event_le (A := fun s l => ¬ A s l) (B := fun y => ¬ A (pick dets y) (pick obs y))
    fun s l y shows a => shows.1 ▸ shows.2 ▸ a
  rw [turn] at upper lower
  have left := C.expect_not A
  have right := h.law.pr_not fun n => A (pick dets n.odd) (pick obs n.odd)
  exact Rat.le_antisymm upper (by grind)

/-- The logical error rate is the probability that the channels leave symptoms on which the decoder errs. -/
theorem ler_eq (D : Nat → Nat) : C.ler D = (Drawn.noise C.den cs).Pr fun n => D (pick dets n.odd) ≠ pick obs n.odd :=
  (C.ler_expect D).trans (h.event_eq fun s l => D s ≠ l)

/-- At least `k` symptoms are left with probability at most `T ^ k / k!`, where `T` is the sum of all prices. -/
theorem many (n k : Nat) : (Drawn.noise C.den cs).Pr (fun t => ∃ F ∈ subsets n k, ∀ i ∈ F, t.odd i = true) ≤
    power (rsum (List.range n) price) k := by
  have cover := flipped_cover h.exclusive h.priced (subsets n k) (A := fun y => ∃ F ∈ subsets n k, ∀ i ∈ F, y i = true)
    fun _ ⟨F, hF, all⟩ => ⟨F, hF, (mem_subsets hF).1, all⟩
  rw [← noise_odd] at cover
  exact Rat.le_trans cover (subsets_le h.price_nonneg n k)

/-- **Limits from both sides.**  Whatever a decoder within the contract does, it fails when all lightest explanations are
wrong, and only when one of them is. -/
theorem between {G : Graph} (same : dets = G.map (·.dets) ∧ obs = G.map (·.obs)) {D : Nat → Nat} {κ : Nat}
    (hD : MinWeight G D κ) :
    (Drawn.noise C.den cs).Pr (fun n => G.Sure κ n.odd) ≤ C.ler D ∧ C.ler D ≤ (Drawn.noise C.den cs).Pr fun n => G.Maybe κ n.odd := by
  rw [h.ler_eq D]
  have syn (y : Choice) : pick dets y = G.syndrome y := by rw [Graph.syndrome_eq, same.1]
  have ob (y : Choice) : pick obs y = G.observables y := by rw [Graph.observables_eq, same.2]
  refine ⟨h.law.pr_mono fun n sure => ?_, h.law.pr_mono fun n err => ?_⟩
  · obtain ⟨x, best, answer⟩ := hD _ ⟨n.odd, rfl⟩
    rw [syn, ob, ← answer]; exact sure x best
  · obtain ⟨x, best, answer⟩ := hD _ ⟨n.odd, rfl⟩
    rw [syn, ob, ← answer] at err; exact ⟨x, best, err⟩

end Acting

/-! ## The list of the circuit -/

/-- **The noisy operations of the circuit, seen from its symptoms `G`.**  One channel for each noisy operation, in the order
of the circuit.  A channel has one option for each fault of the operation, with the numerator of its probability, and the
option is marked with the first symptom of `G` that flips the detectors and the observables which this fault alone
inverts (`Circuit.symptom`), or with nothing if no symptom does. -/
def Circuit.symptomChannels (C : Circuit) (G : Graph) : List Channel := Track.channels (C.symptom G) C.ops

/-- The list depends only on what the symptoms flip, and not on their weights. -/
theorem Circuit.symptomChannels_congr (C : Circuit) {G G' : Graph} (dets : G.map (·.dets) = G'.map (·.dets))
    (obs : G.map (·.obs) = G'.map (·.obs)) : C.symptomChannels G = C.symptomChannels G' := by
  have same (p : Nat → Nat → Bool) (G : Graph) :
      G.findIdx? (fun g => p g.dets g.obs) = ((G.map (·.dets)).zip (G.map (·.obs))).findIdx? fun a => p a.1 a.2 := by
    rw [List.zip_map', List.findIdx?_map]; rfl
  have : C.symptom G = C.symptom G' := funext fun m => by
    have := same fun d o => d == parities m C.detectors && o == parities m C.observables
    rw [Circuit.symptom, Circuit.symptom, this G, this G', dets, obs]
  rw [symptomChannels, symptomChannels, this]

/-- The list of the sweep is the list of `Track`. -/
theorem Sweep.noisy_eq (mark : (Nat → Bool) → Option Nat) (ops : List Op) : Sweep.noisy mark ops = Track.channels mark ops := by
  induction ops with
  | nil => rfl
  | cons op ops ih => cases op <;> simp only [Sweep.noisy, Track.channels, ih]

/-! ## A test for the kernel: no two symptoms flip the same -/

/-- Bit `b` of `x`. -/
def bitOf (b x : Nat) : Bool := Nat.beq (Nat.land (Nat.shiftRight x b) 1) 1

/-- The list has at most one entry. -/
noncomputable def short (l : List Nat) : Bool := List.rec true (fun _ l _ => List.rec true (fun _ _ _ => false) l) l

/-- Split a list by bit `b`, in front of the lists `p` and `q`, and go on with the two parts. -/
noncomputable def split (b : Nat) (go : List Nat → List Nat → Bool) (l : List Nat) : List Nat → List Nat → Bool :=
  List.rec go (fun x _ ih p q => cond (bitOf b x) (ih (x :: p) q) (ih p (x :: q))) l

/-- No two numbers of the list are equal.  The list is split by bit `b - 1`, then each part by the bit below, and so on; a
part with one number or none is done, and after bit 0 no part may have two numbers. -/
noncomputable def apart (b : Nat) : List Nat → Bool :=
  Nat.rec short (fun b ih l => cond (short l) true (split b (fun p q => cond (ih p) (ih q) false) l [] [])) b

private theorem short_sound {l : List Nat} (h : short l = true) : l.Pairwise (· ≠ ·) := by
  match l with
  | [] => exact .nil
  | [_] => exact List.pairwise_singleton _ _
  | _ :: _ :: _ => cases h

private theorem split_eq (b : Nat) (go : List Nat → List Nat → Bool) : ∀ l p q : List Nat, split b go l p q =
    go ((l.filter (bitOf b)).reverse ++ p) ((l.filter fun x => !bitOf b x).reverse ++ q)
  | [], _, _ => rfl
  | x :: l, p, q => by
    show cond (bitOf b x) (split b go l (x :: p) q) (split b go l p (x :: q)) = _
    cases hx : bitOf b x <;> simp [hx, split_eq b go l]

/-- If the numbers with a property are different, and those without it, then all are different. -/
private theorem pairwise_split (p : Nat → Bool) : ∀ l : List Nat, (l.filter p).Pairwise (· ≠ ·) →
    (l.filter fun x => !p x).Pairwise (· ≠ ·) → l.Pairwise (· ≠ ·)
  | [], _, _ => .nil
  | x :: l, h₁, h₂ => by
    rw [List.pairwise_cons]
    cases hx : p x
    · rw [List.filter_cons_of_neg (by simp [hx])] at h₁
      rw [List.filter_cons_of_pos (by simp [hx]), List.pairwise_cons] at h₂
      exact ⟨fun y hy e => h₂.1 y (List.mem_filter.2 ⟨hy, by simp [← e, hx]⟩) e, pairwise_split p l h₁ h₂.2⟩
    · rw [List.filter_cons_of_pos hx, List.pairwise_cons] at h₁
      rw [List.filter_cons_of_neg (by simp [hx])] at h₂
      exact ⟨fun y hy e => h₁.1 y (List.mem_filter.2 ⟨hy, by simp [← e, hx]⟩) e, pairwise_split p l h₁.2 h₂⟩

theorem apart_sound : ∀ (b : Nat) (l : List Nat), apart b l = true → l.Pairwise (· ≠ ·)
  | 0, _, h => short_sound h
  | b + 1, l, h => by
    have h : cond (short l) true (split b (fun p q => cond (apart b p) (apart b q) false) l [] []) = true := h
    cases one : short l
    · rw [one, cond_false, split_eq, List.append_nil, List.append_nil, Bool.cond_false_right, Bool.and_eq_true] at h
      have back {l : List Nat} (h : l.reverse.Pairwise (· ≠ ·)) : l.Pairwise (· ≠ ·) :=
        (List.pairwise_reverse.1 h).imp Ne.symm
      exact pairwise_split (bitOf b) _ (back (apart_sound b _ h.1)) (back (apart_sound b _ h.2))
    · exact short_sound one

end LerProof
namespace DecoderProof.Graph
open LerProof

/-- A number below `2 ^ 64` for what a symptom flips.  Symptoms with different numbers flip different things. -/
def print (P : Nat) (g : Edge) : Nat := Nat.mod (Nat.add g.dets (Nat.mul g.obs 11400714819323198485)) P

/-- The numbers of the symptoms, each evaluated once, in front of the list `l`. -/
noncomputable def prints (P : Nat) (go : List Nat → Bool) (G : Graph) : List Nat → Bool :=
  List.rec go (fun g _ ih l => force (print P g) fun x => ih (x :: l)) G

private theorem prints_eq (P : Nat) (go : List Nat → Bool) : ∀ (G : Graph) (l : List Nat),
    prints P go G l = go ((G.map (print P)).reverse ++ l)
  | [], _ => rfl
  | g :: G, l => by
    show force (print P g) (fun x => prints P go G (x :: l)) = _
    rw [force_eq, prints_eq P go G]; simp

/-- **The test**: the numbers of the symptoms, for the modulus `P`, are different from each other and from the number of
a symptom that flips nothing.  The modulus is free; a test that fails for one modulus may pass for another. -/
noncomputable def apartOk (P : Nat) (G : Graph) : Bool := prints P (apart 64) G [print P ⟨0, [], []⟩]

/-- If the test passes, no symptom flips nothing, and no two symptoms flip the same. -/
theorem apartOk_sound {P : Nat} {G : Graph} (h : G.apartOk P = true) : G.Distinct := by
  rw [apartOk, prints_eq] at h
  have all := (List.pairwise_append.1 (apart_sound 64 _ h))
  have pairs := List.pairwise_map.1 ((List.pairwise_reverse.1 all.1).imp Ne.symm)
  have none (x : Nat) (hx : x ∈ G.map (print P)) : print P ⟨0, [], []⟩ ≠ x :=
    Ne.symm (all.2.2 x (List.mem_reverse.2 hx) _ (List.mem_singleton.2 rfl))
  refine ⟨fun g hg dets obs => none (print P g) (List.mem_map.2 ⟨g, hg, rfl⟩) ?_, fun i j hi hj lt dets obs => ?_⟩
  · rw [print, print, dets, obs]; rfl
  · exact List.pairwise_iff_getElem.1 pairs i j hi hj lt (by rw [print, print, dets, obs])

end DecoderProof.Graph
namespace LerProof
open DecoderProof

/-! ## The list of the circuit acts like its noise -/

/-- **The channels of the circuit act like its noise**, and likewise for the same circuit with weaker noise.  The checks
are those of the backward pass for the symptoms, and the test that the symptoms are different. -/
theorem Sweep.acting {W : Sweep} {C : Circuit} {G : Graph} {A m n X Z : Nat} {accs : List Nat} (h₁ : W.Read C)
    (h₂ : W.Rows A m 0 G) (h₃ : W.accountsOk A m C.den n accs = true) (h₄ : W.Stretches C.den C.ops X Z accs n) {P : Nat}
    (apart : G.apartOk P = true) {r : Rat} (r₀ : 0 ≤ r) (r₁ : r ≤ 1) {C' : Circuit} (below : C'.Below r C) :
    Acting C' (G.map (·.dets)) (G.map (·.obs)) (fun i => r * priceOf G C.den i) (C'.symptomChannels G) := by
  obtain ⟨proper, exclusive, priced, event⟩ :=
    Sweep.symptoms_known h₁ h₂ h₃ h₄ (Graph.apartOk_sound apart) r₀ r₁ below
  rw [Sweep.noisy_eq] at exclusive priced event
  exact ⟨proper, exclusive, priced, fun {E B} hEB => event fun s l y hs hl => hEB s l y ⟨hs, hl⟩⟩

/-- The same for the circuit of the pass itself. -/
theorem Sweep.acting_self {W : Sweep} {C : Circuit} {G : Graph} {A m n X Z : Nat} {accs : List Nat} (h₁ : W.Read C)
    (h₂ : W.Rows A m 0 G) (h₃ : W.accountsOk A m C.den n accs = true) (h₄ : W.Stretches C.den C.ops X Z accs n) {P : Nat}
    (apart : G.apartOk P = true) (pos : 0 < C.den) :
    Acting C (G.map (·.dets)) (G.map (·.obs)) (priceOf G C.den) (C.symptomChannels G) :=
  have h := Sweep.acting h₁ h₂ h₃ h₄ apart (by decide) (by decide) (Circuit.below_self pos)
  ⟨h.proper, h.exclusive, fun i => by have := h.priced i; rwa [Rat.one_mul] at this, h.event_le⟩

/-- The same with the marks named by a graph `G` whose edges flip the same as the symptoms `S`, in the same order. -/
theorem Sweep.acting_graph {W : Sweep} {C : Circuit} {S G : Graph} {A m n X Z : Nat} {accs : List Nat} (h₁ : W.Read C)
    (h₂ : W.Rows A m 0 S) (h₃ : W.accountsOk A m C.den n accs = true) (h₄ : W.Stretches C.den C.ops X Z accs n) {P : Nat}
    (apart : S.apartOk P = true) (pos : 0 < C.den)
    (same : S.map (·.dets) = G.map (·.dets) ∧ S.map (·.obs) = G.map (·.obs)) :
    Acting C (S.map (·.dets)) (S.map (·.obs)) (priceOf S C.den) (C.symptomChannels G) :=
  C.symptomChannels_congr same.1 same.2 ▸ Sweep.acting_self h₁ h₂ h₃ h₄ apart pos

end LerProof
