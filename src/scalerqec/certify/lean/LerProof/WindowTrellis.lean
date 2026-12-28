import LerProof.WindowLines
/-!
# Windows with many paths

A line lists the patterns of one logical operator.  A *trellis* is a layered graph: the arcs of layer `k` lead from the
nodes at distance `k - 1` from the start to the nodes at distance `k`, and every arc is a slot of the window.  A path from
the start to the end takes one arc of every layer, and its arcs together flip the observable alone.

The window lists **the sets of `c` arcs that lie on a path**, each one at most once, however many paths contain it.  Such a set
is a sequence of *runs* (pieces of consecutive arcs) with *gaps* between them.  `J` enumerates the sets together with one
path through each gap, the first arc that leads towards the next run; the arcs of these gap paths are the complement.
The complement is in general the complement of several of the sets.  This is paid for by a bound on the path sums:
`Bounded` says that the products of the probabilities along the paths between any two nodes that are `t` layers apart
add up to at most `cap ^ t`.

* `Trellis.pairs`: whatever is charged to a pattern `τ`, if a pattern and its complement together are charged at least
  `e`, then `J · e` is at most what the sets with `c` arcs are charged with their probabilities, plus what the sets with
  `k` arcs are charged with the weight `cap ^ c` each.
* `Trellis.window`: a window whose slots are the arcs, for any selection of patterns that pays in this way.
* `Trellis.floor`: the window that lists the patterns with `c` or with `k` arcs on, where `c ≠ k`, every arc has a rate
  of at least `low`, the path sums of rates that are not above the true ones are bounded with `cap`, and
  `cap ^ c ≤ low ^ k`.  Its floor is `quiet · J`, the chance that no slot is hit times the value of the enumeration.
-/
namespace LerProof
open DecoderProof
namespace Trellis

/-! ## Sums -/

theorem le_of_eq {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

theorem rsum_filter {α : Type} (p : α → Bool) (l : List α) (f : α → Rat) :
    rsum (l.filter p) f = rsum l fun a => if p a then f a else 0 := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    by_cases h : p a
    · rw [List.filter_cons_of_pos h, rsum_cons, rsum_cons, ih, if_pos h]
    · rw [List.filter_cons_of_neg h, rsum_cons, ih, if_neg h]; grind

theorem rsum_single_le {α : Type} {l : List α} {f : α → Rat} (h : ∀ a ∈ l, 0 ≤ f a) {x : α} (hx : x ∈ l) : f x ≤ rsum l f := by
  induction l with
  | nil => cases hx
  | cons a l ih =>
    have rest := rsum_nonneg fun b hb => h b (List.mem_cons_of_mem _ hb)
    have here := h a List.mem_cons_self
    rw [rsum_cons]
    cases List.mem_cons.1 hx with
    | inl e => rw [e]; grind
    | inr hx => have := ih (fun b hb => h b (List.mem_cons_of_mem _ hb)) hx; grind

/-- In a list without repetitions at most one entry is the given one. -/
theorem rsum_one_le {α : Type} {l : List α} (nodup : l.Nodup) (u : α) (Q : α → Prop) [DecidablePred Q]
    (hQ : ∀ a ∈ l, Q a → a = u) {c : Rat} (c₀ : 0 ≤ c) : rsum l (fun a => if Q a then c else 0) ≤ c := by
  induction l with
  | nil => exact c₀
  | cons a l ih =>
    obtain ⟨ha, nodup⟩ := List.nodup_cons.1 nodup
    have rest := ih nodup fun b hb => hQ b (List.mem_cons_of_mem _ hb)
    rw [rsum_cons]
    by_cases e : Q a
    · have none : rsum l (fun a => if Q a then c else 0) = 0 :=
        (rsum_congr fun b hb => if_neg fun (hb' : Q b) =>
          ha (by rw [hQ a List.mem_cons_self e, ← hQ b (List.mem_cons_of_mem _ hb) hb']; exact hb)).trans (rsum_zero l)
      rw [if_pos e, none]; grind
    · rw [if_neg e]; grind

open Line (sum_succ length_of_mem)

/-- An arc of the graph: its slot, and the nodes it leads from and to. -/
structure Arc where
  slot : Nat
  tail : Nat
  head : Nat

/-- Where the enumeration is: after an arc that is on, at its head `v`; or in a gap, at `w`, on the way to `u`. -/
inductive Mode where
  | run (v : Nat)
  | gap (w u : Nat)

/-- No slot of a layer is on. -/
def zeros (m : Nat) : List Bool := List.replicate m false

/-- One slot of a layer is on: the one between `pre` and `post`. -/
def hot (pre post : List Arc) : List Bool := zeros pre.length ++ true :: zeros post.length

/-- The arcs of a layer, each with the arcs before and after it. -/
def splits : List Arc → List Arc → List (List Arc × Arc × List Arc)
  | _, [] => []
  | pre, a :: post => (pre, a, post) :: splits (pre ++ [a]) post

/-- The first arc that has the property. -/
def first (p : Arc → Bool) (pre : List Arc) (a : Arc) : Bool := p a && pre.all fun b => !p b

/-- The arc leads from `w` towards `u`. -/
def toward (R : Nat → Nat → Bool) (w u : Nat) (a : Arc) : Bool := a.tail == w && (a.head == u || R a.head u)

/-- The number of slots. -/
def width : List (List Arc) → Nat
  | [] => 0
  | A :: ls => width ls + A.length

/-- The slots, layer after layer. -/
def slots : List (List Arc) → List Nat
  | [] => []
  | A :: ls => A.map (·.slot) ++ slots ls

/-! ## Layers of patterns -/

theorem zeros_succ (m : Nat) : zeros (m + 1) = false :: zeros m := rfl

theorem zeros_append (m : Nat) (l : List Bool) : zeros (m + 1) ++ l = zeros m ++ false :: l := by
  induction m with
  | zero => rfl
  | succ m ih => rw [zeros_succ, List.cons_append, ih]; rfl

theorem zeros_mem (m : Nat) : zeros m ∈ Line.all m := by
  induction m with
  | zero => simp [zeros, Line.all]
  | succ m ih => rw [Line.all, zeros_succ]; exact List.mem_append_left _ (List.mem_map.2 ⟨_, ih, rfl⟩)

theorem length_zeros (m : Nat) : (zeros m).length = m := List.length_replicate

theorem length_hot (pre post : List Arc) {a : Arc} : (hot pre post).length = (pre ++ a :: post).length := by
  simp [hot, length_zeros]

theorem mem_splits {pre A : List Arc} {s : List Arc × Arc × List Arc} (h : s ∈ splits pre A) :
    s.1 ++ s.2.1 :: s.2.2 = pre ++ A := by
  induction A generalizing pre with
  | nil => cases h
  | cons a post ih =>
    cases List.mem_cons.1 h with
    | inl e => rw [e]
    | inr h => rw [ih h, List.append_assoc]; rfl

theorem rsum_splits (pre A : List Arc) (F : Arc → Rat) : rsum (splits pre A) (fun s => F s.2.1) = rsum A F := by
  induction A generalizing pre with
  | nil => rfl
  | cons a post ih => rw [splits, rsum_cons, rsum_cons, ih]

/-- The patterns of two layers. -/
theorem sum_append (n m : Nat) (F : List Bool → Rat) :
    rsum (Line.all (n + m)) F = rsum (Line.all m) fun a => rsum (Line.all n) fun b => F (a ++ b) := by
  induction m generalizing F with
  | zero => show rsum (Line.all n) F = rsum (Line.all n) F + 0; grind
  | succ m ih =>
    show rsum (Line.all ((n + m) + 1)) F = _
    rw [sum_succ, sum_succ, ih, ih]; rfl

/-- Among the patterns of a layer are the one with no slot on and those with one slot on. -/
theorem layer_le (pre A : List Arc) (G : List Bool → Rat) (G₀ : ∀ l, 0 ≤ G l) :
    G (zeros pre.length ++ zeros A.length) + rsum (splits pre A) (fun s => G (hot s.1 s.2.2))
      ≤ rsum (Line.all A.length) fun l => G (zeros pre.length ++ l) := by
  induction A generalizing pre with
  | nil =>
    show _ + 0 ≤ rsum [[]] _
    simp only [rsum_cons, rsum_nil, List.length_nil]
    show G (zeros pre.length ++ zeros 0) + 0 ≤ G (zeros pre.length ++ []) + 0
    exact Rat.le_refl
  | cons a post ih =>
    have rest := ih (pre ++ [a])
    rw [List.length_append] at rest
    simp only [List.length_cons, List.length_nil, Nat.zero_add] at rest
    rw [zeros_append] at rest
    have same : (fun l => G (zeros (pre.length + 1) ++ l)) = fun l => G (zeros pre.length ++ false :: l) :=
      funext fun l => by rw [zeros_append]
    rw [same] at rest
    have one : G (hot pre post) ≤ rsum (Line.all post.length) fun l => G (zeros pre.length ++ true :: l) :=
      rsum_single_le (f := fun l => G (zeros pre.length ++ true :: l)) (fun _ _ => G₀ _) (zeros_mem post.length)
    show G (zeros pre.length ++ zeros (post.length + 1)) + (G (hot pre post) + rsum (splits (pre ++ [a]) post) _)
      ≤ rsum (Line.all (post.length + 1)) _
    rw [sum_succ, zeros_succ]
    grind

/-! ## What the patterns of a layer count, weigh and flip -/

theorem cnt_append (a b : List Bool) : Line.cnt (a ++ b) = Line.cnt a + Line.cnt b := by
  induction a with
  | nil => show Line.cnt b = 0 + Line.cnt b; omega
  | cons x a ih => show _ + Line.cnt (a ++ b) = _ + Line.cnt a + Line.cnt b; rw [ih]; omega

theorem cnt_zeros (m : Nat) : Line.cnt (zeros m) = 0 := by
  induction m with
  | zero => rfl
  | succ m ih => rw [zeros_succ]; show 0 + Line.cnt (zeros m) = 0; rw [ih]

theorem cnt_hot (pre post : List Arc) : Line.cnt (hot pre post) = 1 := by
  rw [hot, cnt_append, cnt_zeros]; show 0 + (1 + Line.cnt (zeros post.length)) = 1; rw [cnt_zeros]

theorem pick_append {v₁ : List Rat} (v₂ : List Rat) {a : List Bool} (b : List Bool) (len : a.length = v₁.length) :
    Line.pick (v₁ ++ v₂) (a ++ b) = Line.pick v₁ a * Line.pick v₂ b := by
  induction v₁ generalizing a with
  | nil =>
    obtain rfl := List.length_eq_zero_iff.1 len
    show Line.pick v₂ b = 1 * Line.pick v₂ b; grind
  | cons x v ih =>
    cases a with
    | nil => cases len
    | cons y a =>
      show (if y then x else 1) * Line.pick (v ++ v₂) (a ++ b) = (if y then x else 1) * Line.pick v a * Line.pick v₂ b
      rw [ih (by simpa using len)]; grind

theorem pick_zeros (v : List Rat) (m : Nat) : Line.pick v (zeros m) = 1 := by
  induction v generalizing m with
  | nil => rfl
  | cons x v ih =>
    cases m with
    | zero => show (1 : Rat) * Line.pick v (zeros 0) = 1; rw [ih]; grind
    | succ m => show (1 : Rat) * Line.pick v (zeros m) = 1; rw [ih]; grind

theorem pick_hot (f : Arc → Rat) (pre : List Arc) (a : Arc) (post : List Arc) :
    Line.pick ((pre ++ a :: post).map f) (hot pre post) = f a := by
  rw [List.map_append, hot, pick_append _ _ (by simp [length_zeros]), pick_zeros]
  show 1 * (f a * Line.pick (post.map f) (zeros post.length)) = f a
  rw [pick_zeros]; grind

theorem flips_append (name : Nat → Nat) {r₁ : List Nat} (r₂ : List Nat) {a : List Bool} (b : List Bool)
    (len : a.length = r₁.length) : Line.flips name (r₁ ++ r₂) (a ++ b) = Line.flips name r₁ a ^^^ Line.flips name r₂ b := by
  induction r₁ generalizing a with
  | nil =>
    obtain rfl := List.length_eq_zero_iff.1 len
    show Line.flips name r₂ b = 0 ^^^ Line.flips name r₂ b; rw [Nat.zero_xor]
  | cons r rs ih =>
    cases a with
    | nil => cases len
    | cons y a =>
      show (if y then name r else 0) ^^^ Line.flips name (rs ++ r₂) (a ++ b) = ((if y then name r else 0) ^^^ Line.flips name rs a) ^^^ _
      rw [ih (by simpa using len), Nat.xor_assoc]

theorem flips_zeros (name : Nat → Nat) (rs : List Nat) (m : Nat) : Line.flips name rs (zeros m) = 0 := by
  induction rs generalizing m with
  | nil => rfl
  | cons r rs ih =>
    cases m with
    | zero => show 0 ^^^ Line.flips name rs (zeros 0) = 0; rw [ih]; rfl
    | succ m => show 0 ^^^ Line.flips name rs (zeros m) = 0; rw [ih]; rfl

theorem flips_hot (name : Nat → Nat) (pre : List Arc) (a : Arc) (post : List Arc) :
    Line.flips name ((pre ++ a :: post).map (·.slot)) (hot pre post) = name a.slot := by
  rw [List.map_append, hot, flips_append _ _ _ (by simp [length_zeros]), flips_zeros]
  show 0 ^^^ (name a.slot ^^^ Line.flips name (post.map (·.slot)) (zeros post.length)) = name a.slot
  rw [flips_zeros, Nat.zero_xor, Nat.xor_zero]

/-! ## The sums on the right -/

/-- What the patterns with `c` slots on are charged, each with the product of the weights of its slots. -/
noncomputable def HV (x : Nat → Rat) (ls : List (List Arc)) (c : Nat) (Φ : List Bool → Rat) : Rat :=
  rsum (Line.all (width ls)) fun bs => ind (Line.cnt bs = c) * (Line.pick ((slots ls).map x) bs * Φ bs)

/-- The same for one slot less, and nothing if there is none. -/
noncomputable def HVpred (x : Nat → Rat) (ls : List (List Arc)) : Nat → (List Bool → Rat) → Rat
  | 0, _ => 0
  | c + 1, Φ => HV x ls c Φ

theorem HV_nonneg {x : Nat → Rat} (x₀ : ∀ r, 0 ≤ x r) (ls : List (List Arc)) (c : Nat) {Φ : List Bool → Rat}
    (Φ₀ : ∀ l, 0 ≤ Φ l) : 0 ≤ HV x ls c Φ :=
  rsum_nonneg fun bs _ => Rat.mul_nonneg (ind_nonneg _) (Rat.mul_nonneg
    (Line.pick_nonneg (fun y hy => by obtain ⟨r, _, rfl⟩ := List.mem_map.1 hy; exact x₀ r) bs) (Φ₀ bs))

theorem HVpred_nonneg {x : Nat → Rat} (x₀ : ∀ r, 0 ≤ x r) (ls : List (List Arc)) (c : Nat) {Φ : List Bool → Rat}
    (Φ₀ : ∀ l, 0 ≤ Φ l) : 0 ≤ HVpred x ls c Φ := by
  cases c with
  | zero => exact Rat.le_refl
  | succ c => exact HV_nonneg x₀ ls c Φ₀

/-- The patterns of the layers split by what the first layer shows: nothing, or one slot. -/
theorem HV_cons {x : Nat → Rat} (x₀ : ∀ r, 0 ≤ x r) (A : List Arc) (ls : List (List Arc)) (c : Nat) {Φ : List Bool → Rat}
    (Φ₀ : ∀ l, 0 ≤ Φ l) :
    HV x ls c (fun r => Φ (zeros A.length ++ r))
        + rsum (splits [] A) (fun s => x s.2.1.slot * HVpred x ls c (fun r => Φ (hot s.1 s.2.2 ++ r)))
      ≤ HV x (A :: ls) c Φ := by
  let F (bs : List Bool) : Rat := ind (Line.cnt bs = c) * (Line.pick ((slots (A :: ls)).map x) bs * Φ bs)
  have F₀ (bs : List Bool) : 0 ≤ F bs := Rat.mul_nonneg (ind_nonneg _) (Rat.mul_nonneg
    (Line.pick_nonneg (fun y hy => by obtain ⟨r, _, rfl⟩ := List.mem_map.1 hy; exact x₀ r) bs) (Φ₀ bs))
  let G (blk : List Bool) : Rat := rsum (Line.all (width ls)) fun r => F (blk ++ r)
  have G₀ (blk : List Bool) : 0 ≤ G blk := rsum_nonneg fun r _ => F₀ _
  have key := layer_le [] A G G₀
  have whole : HV x (A :: ls) c Φ = rsum (Line.all A.length) fun l => G l := sum_append (width ls) A.length F
  have wts : (slots (A :: ls)).map x = (A.map fun a => x a.slot) ++ (slots ls).map x := by
    show ((A.map (·.slot)) ++ slots ls).map x = _
    rw [List.map_append, List.map_map]; rfl
  have none : G (zeros A.length) = HV x ls c (fun r => Φ (zeros A.length ++ r)) := by
    refine rsum_congr fun r _ => ?_
    show ind (Line.cnt (zeros A.length ++ r) = c) * (Line.pick ((slots (A :: ls)).map x) (zeros A.length ++ r) * _) = _
    rw [wts, cnt_append, cnt_zeros, Nat.zero_add, pick_append _ _ (by simp [length_zeros]), pick_zeros, Rat.one_mul]
  have one (s : List Arc × Arc × List Arc) (hs : s ∈ splits [] A) :
      x s.2.1.slot * HVpred x ls c (fun r => Φ (hot s.1 s.2.2 ++ r)) ≤ G (hot s.1 s.2.2) := by
    have eq : s.1 ++ s.2.1 :: s.2.2 = A := mem_splits hs
    cases c with
    | zero => show _ * (0 : Rat) ≤ _; rw [Rat.mul_zero]; exact G₀ _
    | succ c =>
      show x s.2.1.slot * HV x ls c _ ≤ _
      rw [HV, ← rsum_mul]
      refine le_of_eq (rsum_congr fun r _ => ?_)
      show _ = ind (Line.cnt (hot s.1 s.2.2 ++ r) = c + 1) * (Line.pick ((slots (A :: ls)).map x) (hot s.1 s.2.2 ++ r) * _)
      have len : (hot s.1 s.2.2).length = (A.map fun a => x a.slot).length := by
        rw [List.length_map, ← eq]; simp [hot, length_zeros]
      have hp : Line.pick (A.map fun a => x a.slot) (hot s.1 s.2.2) = x s.2.1.slot := by
        rw [← eq]; exact pick_hot (fun a => x a.slot) s.1 s.2.1 s.2.2
      have same : ind (Line.cnt (hot s.1 s.2.2 ++ r) = c + 1) = ind (Line.cnt r = c) := by
        rw [cnt_append, cnt_hot]
        by_cases e : Line.cnt r = c
        · rw [ind_true e, ind_true (by omega)]
        · rw [ind_false e, ind_false (by omega)]
      rw [wts, pick_append _ _ len, hp, same]; grind
  have sum := rsum_le one
  rw [whole]
  have key' : G (zeros A.length) + rsum (splits [] A) (fun s => G (hot s.1 s.2.2)) ≤ rsum (Line.all A.length) fun l => G l := key
  rw [← none]
  grind

/-! ## The enumeration -/

/-- Is the enumeration at the end `fin`. -/
def final (fin : Nat) : Mode → Bool
  | .run v => v == fin
  | .gap w u => w == u && u == fin

/-- The node where the enumeration is. -/
def Mode.node : Mode → Nat
  | .run v => v
  | .gap w _ => w

/-- What the layers that follow contribute: from a mode, with `c` more arcs on and `k` more arcs off, for a charge `Ψ` on the
two patterns (the arcs that are on, the arcs that are off). -/
abbrev Cont := Mode → Nat → Nat → (List Bool → List Bool → Rat) → Rat

/-- An arc that leaves `v` is on. -/
noncomputable def onPart (x : Nat → Rat) (A : List Arc) (K : Cont) (v : Nat) :
    Nat → Nat → (List Bool → List Bool → Rat) → Rat
  | 0, _, _ => 0
  | c + 1, k, Ψ => rsum (splits [] A) fun s =>
      if s.2.1.tail = v then
        x s.2.1.slot * K (.run s.2.1.head) c k (fun a b => Ψ (hot s.1 s.2.2 ++ a) (zeros A.length ++ b))
      else 0

/-- The first arc that leads from `w` towards `u` is off. -/
noncomputable def gapStep (R : Nat → Nat → Bool) (A : List Arc) (K : Cont) (w u c : Nat) :
    Nat → (List Bool → List Bool → Rat) → Rat
  | 0, _ => 0
  | k + 1, Ψ => rsum (splits [] A) fun s =>
      if first (toward R w u) s.1 s.2.1 then
        K (.gap s.2.1.head u) c k (fun a b => Ψ (zeros A.length ++ a) (hot s.1 s.2.2 ++ b))
      else 0

/-- After the last layer. -/
noncomputable def base (fin : Nat) : Cont := fun m c k Ψ => if c = 0 ∧ k = 0 ∧ final fin m = true then Ψ [] [] else 0

/-- One layer.  After an arc that is on, the next arc of the path is on too, or a gap begins: it leads to any node `u` that
can be reached.  In a gap the path follows the first arcs towards `u`, and at `u` the next arc is on. -/
noncomputable def step (x : Nat → Rat) (R : Nat → Nat → Bool) (nodes : List Nat) (A : List Arc) (K : Cont) : Cont
  | .run v, c, k, Ψ => onPart x A K v c k Ψ + rsum (nodes.filter (R v)) fun u => gapStep R A K v u c k Ψ
  | .gap w u, c, k, Ψ => if w = u then onPart x A K u c k Ψ else gapStep R A K w u c k Ψ

/-- **The enumeration** of the sets of arcs on a path, each with one path through its gaps. -/
noncomputable def J (x : Nat → Rat) (R : Nat → Nat → Bool) (nodes : List Nat) (fin : Nat) (ls : List (List Arc)) : Cont :=
  ls.foldr (step x R nodes) (base fin)

/-- The value is not negative. -/
def Cont.Nonneg (K : Cont) : Prop := ∀ m c k Ψ, (∀ a b, 0 ≤ Ψ a b) → 0 ≤ K m c k Ψ

/-- The value adds up. -/
def Cont.Add (K : Cont) : Prop := ∀ m c k Ψ₁ Ψ₂, K m c k (fun a b => Ψ₁ a b + Ψ₂ a b) = K m c k Ψ₁ + K m c k Ψ₂

/-- The value scales. -/
def Cont.Scale (K : Cont) : Prop := ∀ m c k (t : Rat) Ψ, K m c k (fun a b => t * Ψ a b) = t * K m c k Ψ

section
variable {x : Nat → Rat} {R : Nat → Nat → Bool} {nodes : List Nat} {fin : Nat}

theorem onPart_nonneg (x₀ : ∀ r, 0 ≤ x r) (A : List Arc) {K : Cont} (K₀ : K.Nonneg) (v c k : Nat)
    {Ψ : List Bool → List Bool → Rat} (Ψ₀ : ∀ a b, 0 ≤ Ψ a b) : 0 ≤ onPart x A K v c k Ψ := by
  cases c with
  | zero => exact Rat.le_refl
  | succ c =>
    refine rsum_nonneg fun s _ => ?_
    split
    · exact Rat.mul_nonneg (x₀ _) (K₀ _ _ _ _ fun a b => Ψ₀ _ _)
    · exact Rat.le_refl

theorem gapStep_nonneg (A : List Arc) {K : Cont} (K₀ : K.Nonneg) (w u c k : Nat)
    {Ψ : List Bool → List Bool → Rat} (Ψ₀ : ∀ a b, 0 ≤ Ψ a b) : 0 ≤ gapStep R A K w u c k Ψ := by
  cases k with
  | zero => exact Rat.le_refl
  | succ k =>
    refine rsum_nonneg fun s _ => ?_
    split
    · exact K₀ _ _ _ _ fun a b => Ψ₀ _ _
    · exact Rat.le_refl

theorem base_nonneg : (base fin).Nonneg := fun m c k Ψ Ψ₀ => by
  unfold base; split
  · exact Ψ₀ _ _
  · exact Rat.le_refl

theorem step_nonneg (x₀ : ∀ r, 0 ≤ x r) (A : List Arc) {K : Cont} (K₀ : K.Nonneg) : (step x R nodes A K).Nonneg :=
  fun m c k Ψ Ψ₀ => by
    cases m with
    | run v =>
      exact Rat.add_nonneg (onPart_nonneg x₀ A K₀ v c k Ψ₀) (rsum_nonneg fun u _ => gapStep_nonneg A K₀ v u c k Ψ₀)
    | gap w u =>
      show 0 ≤ if w = u then _ else _
      split
      · exact onPart_nonneg x₀ A K₀ u c k Ψ₀
      · exact gapStep_nonneg A K₀ w u c k Ψ₀

theorem J_nonneg (x₀ : ∀ r, 0 ≤ x r) (ls : List (List Arc)) : (J x R nodes fin ls).Nonneg := by
  induction ls with
  | nil => exact base_nonneg
  | cons A ls ih => exact step_nonneg x₀ A ih

theorem onPart_add (A : List Arc) {K : Cont} (hK : K.Add) (v c k : Nat) (Ψ₁ Ψ₂ : List Bool → List Bool → Rat) :
    onPart x A K v c k (fun a b => Ψ₁ a b + Ψ₂ a b) = onPart x A K v c k Ψ₁ + onPart x A K v c k Ψ₂ := by
  cases c with
  | zero => show (0 : Rat) = 0 + 0; grind
  | succ c =>
    show rsum _ _ = rsum _ _ + rsum _ _
    rw [← rsum_add]
    refine rsum_congr fun s _ => ?_
    by_cases e : s.2.1.tail = v
    · simp only [if_pos e]
      rw [hK _ _ _ (fun a b => Ψ₁ (hot s.1 s.2.2 ++ a) (zeros A.length ++ b)) fun a b => Ψ₂ (hot s.1 s.2.2 ++ a) (zeros A.length ++ b)]
      grind
    · simp only [if_neg e]; grind

theorem gapStep_add (A : List Arc) {K : Cont} (hK : K.Add) (w u c k : Nat) (Ψ₁ Ψ₂ : List Bool → List Bool → Rat) :
    gapStep R A K w u c k (fun a b => Ψ₁ a b + Ψ₂ a b) = gapStep R A K w u c k Ψ₁ + gapStep R A K w u c k Ψ₂ := by
  cases k with
  | zero => show (0 : Rat) = 0 + 0; grind
  | succ k =>
    show rsum _ _ = rsum _ _ + rsum _ _
    rw [← rsum_add]
    refine rsum_congr fun s _ => ?_
    by_cases e : first (toward R w u) s.1 s.2.1 = true
    · simp only [if_pos e]
      exact hK _ _ _ (fun a b => Ψ₁ (zeros A.length ++ a) (hot s.1 s.2.2 ++ b)) fun a b => Ψ₂ (zeros A.length ++ a) (hot s.1 s.2.2 ++ b)
    · simp only [if_neg e]; grind

theorem base_add : (base fin).Add := fun m c k Ψ₁ Ψ₂ => by
  show (if _ then _ else _) = (if _ then _ else _) + (if _ then _ else _)
  split <;> grind

theorem step_add (A : List Arc) {K : Cont} (hK : K.Add) : (step x R nodes A K).Add := fun m c k Ψ₁ Ψ₂ => by
  cases m with
  | run v =>
    show onPart x A K v c k _ + rsum _ _ = (onPart x A K v c k Ψ₁ + rsum _ _) + (onPart x A K v c k Ψ₂ + rsum _ _)
    rw [onPart_add A hK, rsum_congr fun u _ => gapStep_add A hK v u c k Ψ₁ Ψ₂, rsum_add]
    grind
  | gap w u =>
    show (if w = u then _ else _) = (if w = u then _ else _) + (if w = u then _ else _)
    split
    · exact onPart_add A hK u c k Ψ₁ Ψ₂
    · exact gapStep_add A hK w u c k Ψ₁ Ψ₂

theorem J_add (ls : List (List Arc)) : (J x R nodes fin ls).Add := by
  induction ls with
  | nil => exact base_add
  | cons A ls ih => exact step_add A ih

theorem onPart_scale (A : List Arc) {K : Cont} (hK : K.Scale) (v c k : Nat) (t : Rat) (Ψ : List Bool → List Bool → Rat) :
    onPart x A K v c k (fun a b => t * Ψ a b) = t * onPart x A K v c k Ψ := by
  cases c with
  | zero => show (0 : Rat) = t * 0; grind
  | succ c =>
    show rsum _ _ = t * rsum _ _
    rw [← rsum_mul]
    refine rsum_congr fun s _ => ?_
    by_cases e : s.2.1.tail = v
    · simp only [if_pos e]
      rw [hK _ _ _ t fun a b => Ψ (hot s.1 s.2.2 ++ a) (zeros A.length ++ b)]
      grind
    · simp only [if_neg e]; grind

theorem gapStep_scale (A : List Arc) {K : Cont} (hK : K.Scale) (w u c k : Nat) (t : Rat) (Ψ : List Bool → List Bool → Rat) :
    gapStep R A K w u c k (fun a b => t * Ψ a b) = t * gapStep R A K w u c k Ψ := by
  cases k with
  | zero => show (0 : Rat) = t * 0; grind
  | succ k =>
    show rsum _ _ = t * rsum _ _
    rw [← rsum_mul]
    refine rsum_congr fun s _ => ?_
    by_cases e : first (toward R w u) s.1 s.2.1 = true
    · simp only [if_pos e]
      exact hK _ _ _ t fun a b => Ψ (zeros A.length ++ a) (hot s.1 s.2.2 ++ b)
    · simp only [if_neg e]; grind

theorem base_scale : (base fin).Scale := fun m c k t Ψ => by
  show (if _ then _ else _) = t * (if _ then _ else _)
  split <;> grind

theorem step_scale (A : List Arc) {K : Cont} (hK : K.Scale) : (step x R nodes A K).Scale := fun m c k t Ψ => by
  cases m with
  | run v =>
    show onPart x A K v c k _ + rsum _ _ = t * (onPart x A K v c k Ψ + rsum _ _)
    rw [onPart_scale A hK, rsum_congr fun u _ => gapStep_scale A hK v u c k t Ψ, rsum_mul]
    grind
  | gap w u =>
    show (if w = u then _ else _) = t * (if w = u then _ else _)
    split
    · exact onPart_scale A hK u c k t Ψ
    · exact gapStep_scale A hK w u c k t Ψ

theorem J_scale (ls : List (List Arc)) : (J x R nodes fin ls).Scale := by
  induction ls with
  | nil => exact base_scale
  | cons A ls ih => exact step_scale A ih

end

/-! ## A pattern and its complement -/

theorem xor_mid (V H F : Nat) : (V ^^^ H) ^^^ (H ^^^ F) = V ^^^ F := by
  rw [Nat.xor_assoc, ← Nat.xor_assoc H H F, Nat.xor_self, Nat.zero_xor]

/-- The two patterns of every set that is enumerated differ, in what they flip, by what lies between the node of the mode
and the end.  So the value only depends on the charge of such pairs. -/
def Cont.Valid (name pot : Nat → Nat) (fin : Nat) (rs : List Nat) (K : Cont) : Prop :=
  ∀ m c k Ψ Ψ', (∀ a b, Line.flips name rs a ^^^ Line.flips name rs b = pot m.node ^^^ pot fin → Ψ a b ≤ Ψ' a b) →
    K m c k Ψ ≤ K m c k Ψ'

section
variable {x : Nat → Rat} {R : Nat → Nat → Bool} {nodes : List Nat} {fin : Nat} {name pot : Nat → Nat}

theorem first_tail {w u : Nat} {pre : List Arc} {a : Arc} (h : first (toward R w u) pre a = true) : a.tail = w := by
  simp only [first, toward, Bool.and_eq_true, beq_iff_eq] at h
  exact h.1.1

theorem base_valid : (base fin).Valid name pot fin [] := fun m c k Ψ Ψ' h => by
  show (if _ then _ else _) ≤ (if _ then _ else _)
  split
  · next cond =>
    refine h _ _ ?_
    have at_end : m.node = fin := by
      have f := cond.2.2
      cases m with
      | run v => exact beq_iff_eq.1 f
      | gap w u =>
        simp only [final, Bool.and_eq_true, beq_iff_eq] at f
        exact f.1.trans f.2
    rw [at_end, Nat.xor_self, Nat.xor_self]
  · exact Rat.le_refl

theorem onPart_valid (x₀ : ∀ r, 0 ≤ x r) {A : List Arc} (arcs : ∀ a ∈ A, name a.slot = pot a.tail ^^^ pot a.head)
    {rs : List Nat} {K : Cont} (hK : K.Valid name pot fin rs) (v c k : Nat) {Ψ Ψ' : List Bool → List Bool → Rat}
    (h : ∀ a b, Line.flips name (A.map (·.slot) ++ rs) a ^^^ Line.flips name (A.map (·.slot) ++ rs) b = pot v ^^^ pot fin →
      Ψ a b ≤ Ψ' a b) : onPart x A K v c k Ψ ≤ onPart x A K v c k Ψ' := by
  cases c with
  | zero => exact Rat.le_refl
  | succ c =>
    refine rsum_le fun s hs => ?_
    have eq : s.1 ++ s.2.1 :: s.2.2 = A := mem_splits hs
    by_cases e : s.2.1.tail = v
    · simp only [if_pos e]
      refine Rat.mul_le_mul_of_nonneg_left (hK _ _ _ _ _ fun a b hab => h _ _ ?_) (x₀ _)
      have mem : s.2.1 ∈ A := by rw [← eq]; simp
      have len₁ : (hot s.1 s.2.2).length = (A.map (·.slot)).length := by rw [List.length_map, ← eq]; simp [hot, length_zeros]
      have len₂ : (zeros A.length).length = (A.map (·.slot)).length := by rw [List.length_map, length_zeros]
      have fh : Line.flips name (A.map (·.slot)) (hot s.1 s.2.2) = name s.2.1.slot := by
        rw [← eq]; exact flips_hot name s.1 s.2.1 s.2.2
      rw [flips_append name rs a len₁, flips_append name rs b len₂, fh, flips_zeros, Nat.zero_xor, Nat.xor_assoc, hab,
        arcs _ mem, e]
      exact xor_mid _ _ _
    · simp only [if_neg e]; exact Rat.le_refl

theorem gapStep_valid {A : List Arc} (arcs : ∀ a ∈ A, name a.slot = pot a.tail ^^^ pot a.head)
    {rs : List Nat} {K : Cont} (hK : K.Valid name pot fin rs) (w u c k : Nat) {Ψ Ψ' : List Bool → List Bool → Rat}
    (h : ∀ a b, Line.flips name (A.map (·.slot) ++ rs) a ^^^ Line.flips name (A.map (·.slot) ++ rs) b = pot w ^^^ pot fin →
      Ψ a b ≤ Ψ' a b) : gapStep R A K w u c k Ψ ≤ gapStep R A K w u c k Ψ' := by
  cases k with
  | zero => exact Rat.le_refl
  | succ k =>
    refine rsum_le fun s hs => ?_
    have eq : s.1 ++ s.2.1 :: s.2.2 = A := mem_splits hs
    by_cases e : first (toward R w u) s.1 s.2.1 = true
    · simp only [if_pos e]
      refine hK _ _ _ _ _ fun a b hab => h _ _ ?_
      have mem : s.2.1 ∈ A := by rw [← eq]; simp
      have len₁ : (hot s.1 s.2.2).length = (A.map (·.slot)).length := by rw [List.length_map, ← eq]; simp [hot, length_zeros]
      have len₂ : (zeros A.length).length = (A.map (·.slot)).length := by rw [List.length_map, length_zeros]
      have fh : Line.flips name (A.map (·.slot)) (hot s.1 s.2.2) = name s.2.1.slot := by
        rw [← eq]; exact flips_hot name s.1 s.2.1 s.2.2
      rw [flips_append name rs a len₂, flips_append name rs b len₁, fh, flips_zeros, Nat.zero_xor, ← Nat.xor_assoc,
        Nat.xor_comm _ (name s.2.1.slot), Nat.xor_assoc, hab, arcs _ mem, first_tail e]
      exact xor_mid _ _ _
    · simp only [if_neg e]; exact Rat.le_refl

theorem step_valid (x₀ : ∀ r, 0 ≤ x r) {A : List Arc} (arcs : ∀ a ∈ A, name a.slot = pot a.tail ^^^ pot a.head)
    {rs : List Nat} {K : Cont} (hK : K.Valid name pot fin rs) :
    (step x R nodes A K).Valid name pot fin (A.map (·.slot) ++ rs) := fun m c k Ψ Ψ' h => by
  cases m with
  | run v =>
    have one := onPart_valid (K := K) x₀ arcs hK v c k h
    have two := rsum_le (l := nodes.filter (R v)) fun u _ => gapStep_valid (R := R) arcs hK v u c k h
    show onPart x A K v c k Ψ + rsum _ _ ≤ onPart x A K v c k Ψ' + rsum _ _
    grind
  | gap w u =>
    show (if w = u then _ else _) ≤ (if w = u then _ else _)
    split
    · next e => exact onPart_valid x₀ arcs hK u c k (e ▸ h)
    · exact gapStep_valid arcs hK w u c k h

theorem J_valid (x₀ : ∀ r, 0 ≤ x r) {ls : List (List Arc)}
    (arcs : ∀ A ∈ ls, ∀ a ∈ A, name a.slot = pot a.tail ^^^ pot a.head) :
    (J x R nodes fin ls).Valid name pot fin (slots ls) := by
  induction ls with
  | nil => exact base_valid
  | cons A ls ih =>
    exact step_valid x₀ (arcs A List.mem_cons_self) (ih fun B hB => arcs B (List.mem_cons_of_mem _ hB))

end

/-! ## The sets that are on: each one is enumerated at most once -/

theorem mem_splits_pre {pre A : List Arc} {s : List Arc × Arc × List Arc} (h : s ∈ splits pre A) : ∀ b ∈ pre, b ∈ s.1 := by
  induction A generalizing pre with
  | nil => cases h
  | cons a post ih =>
    cases List.mem_cons.1 h with
    | inl e => rw [e]; exact fun b hb => hb
    | inr h => exact fun b hb => ih h b (List.mem_append_left _ hb)

theorem first_none (p : Arc → Bool) {pre : List Arc} (A : List Arc) {b : Arc} (hb : b ∈ pre) (pb : p b = true) :
    rsum (splits pre A) (fun s => if first p s.1 s.2.1 = true then (1 : Rat) else 0) = 0 :=
  (rsum_congr fun s hs => if_neg fun h => by
    simp only [first, Bool.and_eq_true, List.all_eq_true] at h
    have := h.2 b (mem_splits_pre hs b hb)
    simp [pb] at this).trans (rsum_zero _)

/-- At most one arc of a layer is the first with a property. -/
theorem first_le_one (p : Arc → Bool) (pre A : List Arc) :
    rsum (splits pre A) (fun s => if first p s.1 s.2.1 = true then (1 : Rat) else 0) ≤ 1 := by
  induction A generalizing pre with
  | nil => show (0 : Rat) ≤ 1; grind
  | cons a post ih =>
    show (if first p pre a = true then (1 : Rat) else 0) + rsum (splits (pre ++ [a]) post) _ ≤ 1
    by_cases h : first p pre a = true
    · have pa : p a = true := by simp only [first, Bool.and_eq_true] at h; exact h.1
      rw [if_pos h, first_none p post (b := a) (by simp) pa]; grind
    · rw [if_neg h]; have := ih (pre ++ [a]); grind

theorem HV_nil (x : Nat → Rat) (c : Nat) (Φ : List Bool → Rat) : HV x [] c Φ = ind (0 = c) * Φ [] := by
  show ind ((0 : Nat) = c) * ((1 : Rat) * Φ []) + 0 = _; grind

/-- The weight of the gaps that lead to `u`. -/
noncomputable def tw (gs : List (Nat × Nat × Rat)) (u : Nat) : Rat := rsum gs fun g => if g.2.1 = u then g.2.2 else 0

/-- After an arc that is on: the sets are charged at most what `H` says. -/
def Cont.HRun (H : Nat → (List Bool → Rat) → Rat) (K : Cont) : Prop :=
  ∀ v c k Φ, (∀ l, 0 ≤ Φ l) → K (.run v) c k (fun a _ => Φ a) ≤ H c Φ

/-- In gaps that lead to different nodes: the sets are charged at most what `H` says. -/
def Cont.HGap (H : Nat → (List Bool → Rat) → Rat) (K : Cont) : Prop :=
  ∀ (gs : List (Nat × Nat × Rat)) c k Φ, (∀ l, 0 ≤ Φ l) → (∀ g ∈ gs, 0 ≤ g.2.2) → (∀ u, tw gs u ≤ 1) →
    rsum gs (fun g => g.2.2 * K (.gap g.1 g.2.1) c k (fun a _ => Φ a)) ≤ H c Φ

section
variable {x : Nat → Rat} {R : Nat → Nat → Bool} {nodes : List Nat} {fin : Nat}

theorem onPart_on (x₀ : ∀ r, 0 ≤ x r) (A : List Arc) {ls : List (List Arc)} {K : Cont} (hK : K.HRun (HV x ls)) (v c k : Nat)
    {Φ : List Bool → Rat} (Φ₀ : ∀ l, 0 ≤ Φ l) :
    onPart x A K v c k (fun a _ => Φ a)
      ≤ rsum (splits [] A) fun s => x s.2.1.slot * HVpred x ls c (fun r => Φ (hot s.1 s.2.2 ++ r)) := by
  cases c with
  | zero => exact rsum_nonneg fun s _ => by show (0 : Rat) ≤ _ * 0; grind
  | succ c =>
    refine rsum_le fun s _ => ?_
    show (if s.2.1.tail = v then _ else _) ≤ x s.2.1.slot * HV x ls c _
    split
    · exact Rat.mul_le_mul_of_nonneg_left (hK _ c k (fun r => Φ (hot s.1 s.2.2 ++ r)) fun l => Φ₀ _) (x₀ _)
    · exact Rat.mul_nonneg (x₀ _) (HV_nonneg x₀ ls c fun l => Φ₀ _)

theorem gapStep_on (x₀ : ∀ r, 0 ≤ x r) (A : List Arc) {ls : List (List Arc)} {K : Cont} (hK : K.HGap (HV x ls))
    (gs : List (Nat × Nat × Rat)) (c k : Nat) {Φ : List Bool → Rat} (Φ₀ : ∀ l, 0 ≤ Φ l) (ω₀ : ∀ g ∈ gs, 0 ≤ g.2.2)
    (one : ∀ u, tw gs u ≤ 1) :
    rsum gs (fun g => g.2.2 * gapStep R A K g.1 g.2.1 c k (fun a _ => Φ a)) ≤ HV x ls c (fun r => Φ (zeros A.length ++ r)) := by
  cases k with
  | zero =>
    have z : rsum gs (fun g => g.2.2 * gapStep R A K g.1 g.2.1 c 0 (fun a _ => Φ a)) = 0 :=
      (rsum_congr fun g _ => by show g.2.2 * (0 : Rat) = 0; grind).trans (rsum_zero gs)
    rw [z]; exact HV_nonneg x₀ ls c fun l => Φ₀ _
  | succ k =>
    let gs' : List (Nat × Nat × Rat) := gs.flatMap fun g =>
      ((splits [] A).filter fun s => first (toward R g.1 g.2.1) s.1 s.2.1).map fun s => (s.2.1.head, g.2.1, g.2.2)
    have expand (F : Nat × Nat × Rat → Rat) : rsum gs' F = rsum gs fun g => rsum (splits [] A) fun s =>
        if first (toward R g.1 g.2.1) s.1 s.2.1 = true then F (s.2.1.head, g.2.1, g.2.2) else 0 := by
      show rsum (gs.flatMap _) F = _
      rw [rsum_flatMap]; exact rsum_congr fun g _ => by rw [rsum_map, rsum_filter]
    have same : rsum gs (fun g => g.2.2 * gapStep R A K g.1 g.2.1 c (k + 1) (fun a _ => Φ a))
        = rsum gs' fun g => g.2.2 * K (.gap g.1 g.2.1) c k (fun a _ => Φ (zeros A.length ++ a)) := by
      rw [expand]
      refine rsum_congr fun g _ => ?_
      show g.2.2 * rsum _ _ = _
      rw [← rsum_mul]
      exact rsum_congr fun s _ => by split <;> grind
    rw [same]
    refine hK gs' c k (fun r => Φ (zeros A.length ++ r)) (fun l => Φ₀ _) (fun g' h => ?_) fun u => ?_
    · obtain ⟨g, hg, hg'⟩ := List.mem_flatMap.1 h
      obtain ⟨s, _, rfl⟩ := List.mem_map.1 hg'
      exact ω₀ g hg
    · refine Rat.le_trans ?_ (one u)
      show rsum gs' _ ≤ rsum gs _
      rw [expand]
      refine rsum_le fun g hg => ?_
      have W₀ : (0 : Rat) ≤ if g.2.1 = u then g.2.2 else 0 := by split <;> first | exact ω₀ g hg | exact Rat.le_refl
      have form : (rsum (splits [] A) fun s => if first (toward R g.1 g.2.1) s.1 s.2.1 = true then
            (if g.2.1 = u then g.2.2 else 0) else 0)
          = (if g.2.1 = u then g.2.2 else 0) * rsum (splits [] A) fun s =>
            if first (toward R g.1 g.2.1) s.1 s.2.1 = true then (1 : Rat) else 0 := by
        rw [← rsum_mul]; exact rsum_congr fun s _ => by split <;> grind
      rw [form]
      have := Rat.mul_le_mul_of_nonneg_left (first_le_one (toward R g.1 g.2.1) [] A) W₀
      grind

theorem step_hrun (x₀ : ∀ r, 0 ≤ x r) (nodup : nodes.Nodup) (A : List Arc) {ls : List (List Arc)} {K : Cont}
    (hr : K.HRun (HV x ls)) (hg : K.HGap (HV x ls)) : (step x R nodes A K).HRun (HV x (A :: ls)) := by
  intro v c k Φ Φ₀
  have on := onPart_on (K := K) x₀ A hr v c k Φ₀
  have gap := gapStep_on (R := R) x₀ A hg ((nodes.filter (R v)).map fun u => (v, u, (1 : Rat))) c k Φ₀
    (fun g h => by obtain ⟨u, _, rfl⟩ := List.mem_map.1 h; show (0 : Rat) ≤ 1; grind) fun u' => by
      show rsum ((nodes.filter (R v)).map _) _ ≤ 1
      rw [rsum_map]
      exact rsum_one_le (nodup.sublist List.filter_sublist) u' (fun u => u = u') (fun a _ h => h) (c := 1) (by decide)
  rw [rsum_map] at gap
  have cons := HV_cons x₀ A ls c Φ₀
  have eq : (rsum (nodes.filter (R v)) fun u => gapStep R A K v u c k (fun a _ => Φ a))
      = rsum (nodes.filter (R v)) fun u => (1 : Rat) * gapStep R A K v u c k (fun a _ => Φ a) :=
    rsum_congr fun u _ => by grind
  show onPart x A K v c k _ + rsum (nodes.filter (R v)) (fun u => gapStep R A K v u c k _) ≤ _
  rw [eq]
  grind

theorem step_hgap (x₀ : ∀ r, 0 ≤ x r) (A : List Arc) {ls : List (List Arc)} {K : Cont} (K₀ : K.Nonneg)
    (hr : K.HRun (HV x ls)) (hg : K.HGap (HV x ls)) : (step x R nodes A K).HGap (HV x (A :: ls)) := by
  intro gs c k Φ Φ₀ ω₀ one
  have gap := gapStep_on (R := R) x₀ A hg gs c k Φ₀ ω₀ one
  have cons := HV_cons x₀ A ls c Φ₀
  -- the gaps that have arrived
  have arrived : rsum gs (fun g => if g.1 = g.2.1 then g.2.2 * onPart x A K g.2.1 c k (fun a _ => Φ a) else 0)
      ≤ rsum (splits [] A) fun s => x s.2.1.slot * HVpred x ls c (fun r => Φ (hot s.1 s.2.2 ++ r)) := by
    cases c with
    | zero =>
      refine Rat.le_trans (rsum_le (g := fun _ => 0) fun g _ => ?_) ?_
      · show (if g.1 = g.2.1 then g.2.2 * (0 : Rat) else 0) ≤ 0
        split <;> grind
      · rw [rsum_zero]; exact rsum_nonneg fun s _ => by show (0 : Rat) ≤ _ * 0; grind
    | succ c =>
      let T (s : List Arc × Arc × List Arc) : Rat :=
        x s.2.1.slot * K (.run s.2.1.head) c k (fun a _ => Φ (hot s.1 s.2.2 ++ a))
      have T₀ (s : List Arc × Arc × List Arc) : 0 ≤ T s := Rat.mul_nonneg (x₀ _) (K₀ _ _ _ _ fun a b => Φ₀ _)
      have swap : rsum gs (fun g => if g.1 = g.2.1 then g.2.2 * onPart x A K g.2.1 (c + 1) k (fun a _ => Φ a) else 0)
          = rsum (splits [] A) fun s => rsum gs fun g => if g.1 = g.2.1 ∧ s.2.1.tail = g.2.1 then g.2.2 * T s else 0 := by
        rw [rsum_comm]
        refine rsum_congr fun g _ => ?_
        by_cases e : g.1 = g.2.1
        · rw [if_pos e]
          show g.2.2 * rsum _ _ = _
          rw [← rsum_mul]
          refine rsum_congr fun s _ => ?_
          by_cases t : s.2.1.tail = g.2.1
          · rw [if_pos t, if_pos ⟨e, t⟩]
          · rw [if_neg t, if_neg fun h => t h.2]; grind
        · rw [if_neg e]
          exact ((rsum_congr fun s _ => if_neg fun h => e h.1).trans (rsum_zero _)).symm
      rw [swap]
      refine rsum_le fun s _ => ?_
      have le : rsum gs (fun g => if g.1 = g.2.1 ∧ s.2.1.tail = g.2.1 then g.2.2 * T s else 0) ≤ T s * tw gs s.2.1.tail := by
        rw [tw, ← rsum_mul]
        refine rsum_le fun g hg => ?_
        have p := Rat.mul_nonneg (T₀ s) (ω₀ g hg)
        by_cases h : g.1 = g.2.1 ∧ s.2.1.tail = g.2.1
        · rw [if_pos h, if_pos h.2.symm]; grind
        · rw [if_neg h]; split <;> grind
      have t₁ := Rat.mul_le_mul_of_nonneg_left (one s.2.1.tail) (T₀ s)
      have t₂ := Rat.mul_le_mul_of_nonneg_left (hr s.2.1.head c k (fun r => Φ (hot s.1 s.2.2 ++ r)) fun l => Φ₀ _) (x₀ s.2.1.slot)
      show _ ≤ x s.2.1.slot * HV x ls c _
      grind
  refine Rat.le_trans (rsum_le (g := fun g => (if g.1 = g.2.1 then g.2.2 * onPart x A K g.2.1 c k (fun a _ => Φ a) else 0)
    + g.2.2 * gapStep R A K g.1 g.2.1 c k (fun a _ => Φ a)) fun g hg => ?_) ?_
  · have o₀ := onPart_nonneg x₀ A K₀ g.2.1 c k (Ψ := fun a _ => Φ a) fun a b => Φ₀ _
    have g₀ := gapStep_nonneg (R := R) A K₀ g.1 g.2.1 c k (Ψ := fun a _ => Φ a) fun a b => Φ₀ _
    have p₁ := Rat.mul_nonneg (ω₀ g hg) o₀
    have p₂ := Rat.mul_nonneg (ω₀ g hg) g₀
    show g.2.2 * (if g.1 = g.2.1 then onPart x A K g.2.1 c k _ else gapStep R A K g.1 g.2.1 c k _) ≤ _
    by_cases e : g.1 = g.2.1
    · rw [if_pos e, if_pos e]; grind
    · rw [if_neg e, if_neg e]; grind
  · rw [rsum_add]; grind

theorem base_hrun (x : Nat → Rat) : (base fin).HRun (HV x []) := by
  intro v c k Φ Φ₀
  rw [HV_nil]
  show (if _ then Φ [] else 0) ≤ _
  split
  · next h => rw [ind_true h.1.symm]; grind
  · exact Rat.mul_nonneg (ind_nonneg _) (Φ₀ _)

theorem base_hgap (x : Nat → Rat) : (base fin).HGap (HV x []) := by
  intro gs c k Φ Φ₀ ω₀ one
  rw [HV_nil]
  have b₀ : 0 ≤ ind (0 = c) * Φ [] := Rat.mul_nonneg (ind_nonneg _) (Φ₀ _)
  refine Rat.le_trans (rsum_le (g := fun g => ind (0 = c) * Φ [] * (if g.2.1 = fin then g.2.2 else 0)) fun g hg => ?_) ?_
  · show g.2.2 * (if _ then Φ [] else 0) ≤ _
    have p := Rat.mul_nonneg b₀ (ω₀ g hg)
    split
    · next h =>
      have f := h.2.2
      simp only [final, Bool.and_eq_true, beq_iff_eq] at f
      rw [if_pos f.2, ind_true h.1.symm]; grind
    · split <;> grind
  · rw [rsum_mul]
    have := Rat.mul_le_mul_of_nonneg_left (one fin) b₀
    show _ * tw gs fin ≤ _
    grind

/-- Every set of arcs that is on is enumerated at most once. -/
theorem J_on (x₀ : ∀ r, 0 ≤ x r) (nodup : nodes.Nodup) (ls : List (List Arc)) :
    (J x R nodes fin ls).HRun (HV x ls) ∧ (J x R nodes fin ls).HGap (HV x ls) := by
  induction ls with
  | nil => exact ⟨base_hrun x, base_hgap x⟩
  | cons A ls ih => exact ⟨step_hrun x₀ nodup A ih.1 ih.2, step_hgap x₀ A (J_nonneg x₀ ls) ih.1 ih.2⟩

end

/-! ## The sets that are off: a complement is shared by sets of bounded weight -/

open Line (rpow rpow_nonneg)

theorem rpow_add (c : Rat) (a b : Nat) : rpow c (a + b) = rpow c a * rpow c b := by
  induction b with
  | zero => show rpow c a = rpow c a * 1; grind
  | succ b ih => show c * rpow c (a + b) = rpow c a * (c * rpow c b); rw [ih]; grind

/-- The weight of a family of weighted nodes at the node `v`. -/
noncomputable def wt (fam : List (Nat × Rat)) (v : Nat) : Rat := rsum fam fun g => if g.1 = v then g.2 else 0

/-- The family after one more arc that is on. -/
def ext (x : Nat → Rat) (A : List Arc) (fam : List (Nat × Rat)) : List (Nat × Rat) :=
  fam.flatMap fun g => ((splits [] A).filter fun s => decide (s.2.1.tail = g.1)).map fun s => (s.2.1.head, g.2 * x s.2.1.slot)

/-- Along the layers the weights of the family stay below the powers of `cap`: after `t` arcs, at most `cap ^ t` at every
node. -/
def Bounded (x : Nat → Rat) (cap : Rat) : List (List Arc) → List (Nat × Rat) → Nat → Prop
  | [], fam, t => ∀ v, wt fam v ≤ rpow cap t
  | A :: ls, fam, t => (∀ v, wt fam v ≤ rpow cap t) ∧ Bounded x cap ls (ext x A fam) (t + 1)

/-- This holds for the paths that begin at any node of any layer. -/
def AllBounded (x : Nat → Rat) (cap : Rat) : List (List Arc) → Prop
  | [] => True
  | A :: ls => (∀ w, Bounded x cap ls (ext x A [(w, 1)]) 1) ∧ AllBounded x cap ls

/-- After arcs that are on, for a family of nodes: the complements are charged at most `cap ^ (t + c)` each. -/
def Cont.LRun (x : Nat → Rat) (cap : Rat) (ls : List (List Arc)) (K : Cont) : Prop :=
  ∀ (fam : List (Nat × Rat)) t c k Φ, (∀ l, 0 ≤ Φ l) → (∀ g ∈ fam, 0 ≤ g.2) → Bounded x cap ls fam t →
    rsum fam (fun g => g.2 * K (.run g.1) c k (fun _ b => Φ b)) ≤ rpow cap (t + c) * HV (fun _ => 1) ls k Φ

/-- In the gaps from one node to different nodes: the complements are charged at most `cap ^ c` each. -/
def Cont.LGap (cap : Rat) (ls : List (List Arc)) (K : Cont) : Prop :=
  ∀ (w : Nat) (us : List Nat) c k Φ, (∀ l, 0 ≤ Φ l) → us.Nodup →
    rsum us (fun u => K (.gap w u) c k (fun _ b => Φ b)) ≤ rpow cap c * HV (fun _ => 1) ls k Φ

section
variable {x : Nat → Rat} {R : Nat → Nat → Bool} {nodes : List Nat} {fin : Nat} {cap : Rat}

theorem one_nonneg : ∀ r : Nat, (0 : Rat) ≤ (fun _ => 1) r := fun _ => by show (0 : Rat) ≤ 1; decide

theorem rsum_ext (x : Nat → Rat) (A : List Arc) (fam : List (Nat × Rat)) (F : Nat × Rat → Rat) :
    rsum (ext x A fam) F = rsum fam fun g => rsum (splits [] A) fun s =>
      if s.2.1.tail = g.1 then F (s.2.1.head, g.2 * x s.2.1.slot) else 0 := by
  rw [ext, rsum_flatMap]
  refine rsum_congr fun g _ => ?_
  rw [rsum_map, rsum_filter]
  exact rsum_congr fun s _ => by
    by_cases t : s.2.1.tail = g.1
    · rw [if_pos t, if_pos (decide_eq_true t)]
    · rw [if_neg t, if_neg (by simpa using t)]

/-- The arcs that are on next. -/
theorem onPart_off (x₀ : ∀ r, 0 ≤ x r) (cap₀ : 0 ≤ cap) (A : List Arc) {ls : List (List Arc)} {K : Cont}
    (hK : K.LRun x cap ls) (fam : List (Nat × Rat)) (t c k : Nat) {Φ : List Bool → Rat} (Φ₀ : ∀ l, 0 ≤ Φ l)
    (ω₀ : ∀ g ∈ fam, 0 ≤ g.2) (bounded : Bounded x cap ls (ext x A fam) (t + 1)) :
    rsum fam (fun g => g.2 * onPart x A K g.1 c k (fun _ b => Φ b))
      ≤ rpow cap (t + c) * HV (fun _ => 1) ls k (fun r => Φ (zeros A.length ++ r)) := by
  cases c with
  | zero =>
    have z : rsum fam (fun g => g.2 * onPart x A K g.1 0 k (fun _ b => Φ b)) = 0 :=
      (rsum_congr fun g _ => by show g.2 * (0 : Rat) = 0; grind).trans (rsum_zero fam)
    rw [z]; exact Rat.mul_nonneg (rpow_nonneg cap₀ _) (HV_nonneg one_nonneg ls k fun l => Φ₀ _)
  | succ c =>
    have same : rsum fam (fun g => g.2 * onPart x A K g.1 (c + 1) k (fun _ b => Φ b))
        = rsum (ext x A fam) fun g => g.2 * K (.run g.1) c k (fun _ b => Φ (zeros A.length ++ b)) := by
      rw [rsum_ext]
      refine rsum_congr fun g _ => ?_
      show g.2 * rsum _ _ = _
      rw [← rsum_mul]
      exact rsum_congr fun s _ => by split <;> grind
    rw [same, show t + (c + 1) = t + 1 + c by omega]
    refine hK (ext x A fam) (t + 1) c k (fun r => Φ (zeros A.length ++ r)) (fun l => Φ₀ _) (fun g' h => ?_) bounded
    rw [ext] at h
    obtain ⟨g, hg, hg'⟩ := List.mem_flatMap.1 h
    obtain ⟨s, _, rfl⟩ := List.mem_map.1 hg'
    exact Rat.mul_nonneg (ω₀ g hg) (x₀ _)

/-- The arcs that are off next, from the node `w`. -/
theorem gapStep_off (cap₀ : 0 ≤ cap) (A : List Arc) {ls : List (List Arc)} {K : Cont} (hK : K.LGap cap ls) (w : Nat)
    {us : List Nat} (nodup : us.Nodup) (c k : Nat) {Φ : List Bool → Rat} (Φ₀ : ∀ l, 0 ≤ Φ l) :
    rsum us (fun u => gapStep R A K w u c k (fun _ b => Φ b))
      ≤ rpow cap c * rsum (splits [] A) fun s =>
        if s.2.1.tail = w then HVpred (fun _ => 1) ls k (fun r => Φ (hot s.1 s.2.2 ++ r)) else 0 := by
  cases k with
  | zero =>
    have z : rsum us (fun u => gapStep R A K w u c 0 (fun _ b => Φ b)) = 0 := rsum_zero us
    rw [z]
    refine Rat.mul_nonneg (rpow_nonneg cap₀ _) (rsum_nonneg fun s _ => ?_)
    split <;> exact Rat.le_refl
  | succ k =>
    have swap : rsum us (fun u => gapStep R A K w u c (k + 1) (fun _ b => Φ b))
        = rsum (splits [] A) fun s => rsum us fun u =>
          if first (toward R w u) s.1 s.2.1 = true then K (.gap s.2.1.head u) c k (fun _ b => Φ (hot s.1 s.2.2 ++ b)) else 0 :=
      rsum_comm _ _ _
    rw [swap, ← rsum_mul]
    refine rsum_le fun s _ => ?_
    by_cases t : s.2.1.tail = w
    · rw [if_pos t]
      have filtered : (rsum us fun u =>
          if first (toward R w u) s.1 s.2.1 = true then K (.gap s.2.1.head u) c k (fun _ b => Φ (hot s.1 s.2.2 ++ b)) else 0)
          = rsum (us.filter fun u => first (toward R w u) s.1 s.2.1)
            fun u => K (.gap s.2.1.head u) c k (fun _ b => Φ (hot s.1 s.2.2 ++ b)) := (rsum_filter _ _ _).symm
      rw [filtered]
      exact hK s.2.1.head _ c k (fun r => Φ (hot s.1 s.2.2 ++ r)) (fun l => Φ₀ _) (nodup.sublist List.filter_sublist)
    · rw [if_neg t, Rat.mul_zero]
      exact le_of_eq ((rsum_congr fun u _ => if_neg fun h => t (first_tail h)).trans (rsum_zero us))

theorem step_lrun (x₀ : ∀ r, 0 ≤ x r) (cap₀ : 0 ≤ cap) (nodup : nodes.Nodup) (A : List Arc) {ls : List (List Arc)} {K : Cont}
    (hr : K.LRun x cap ls) (hg : K.LGap cap ls) : (step x R nodes A K).LRun x cap (A :: ls) := by
  intro fam t c k Φ Φ₀ ω₀ bounded
  obtain ⟨here, next⟩ := bounded
  have on := onPart_off x₀ cap₀ A hr fam t c k Φ₀ ω₀ next
  have cons := HV_cons one_nonneg A ls k Φ₀
  let P (s : List Arc × Arc × List Arc) : Rat := HVpred (fun _ => 1) ls k (fun r => Φ (hot s.1 s.2.2 ++ r))
  have P₀ (s : List Arc × Arc × List Arc) : 0 ≤ P s := HVpred_nonneg one_nonneg ls k fun l => Φ₀ _
  have c₀ := rpow_nonneg cap₀ c
  have t₀ := rpow_nonneg cap₀ t
  -- the gaps that begin here
  have gaps : rsum fam (fun g => g.2 * rsum (nodes.filter (R g.1)) fun u => gapStep R A K g.1 u c k (fun _ b => Φ b))
      ≤ rpow cap c * rpow cap t * rsum (splits [] A) P := by
    refine Rat.le_trans (rsum_le (g := fun g => g.2 * (rpow cap c * rsum (splits [] A) fun s =>
      if s.2.1.tail = g.1 then P s else 0)) fun g mem => ?_) ?_
    · exact Rat.mul_le_mul_of_nonneg_left
        (gapStep_off cap₀ A hg g.1 (nodup.sublist List.filter_sublist) c k Φ₀) (ω₀ g mem)
    · have swap : rsum fam (fun g => g.2 * (rpow cap c * rsum (splits [] A) fun s => if s.2.1.tail = g.1 then P s else 0))
          = rsum (splits [] A) fun s => rpow cap c * P s * wt fam s.2.1.tail := by
        have inner (g : Nat × Rat) : g.2 * (rpow cap c * rsum (splits [] A) fun s => if s.2.1.tail = g.1 then P s else 0)
            = rsum (splits [] A) fun s => rpow cap c * P s * (if g.1 = s.2.1.tail then g.2 else 0) := by
          rw [← rsum_mul, ← rsum_mul]
          refine rsum_congr fun s _ => ?_
          by_cases e : s.2.1.tail = g.1
          · rw [if_pos e, if_pos e.symm]; grind
          · rw [if_neg e, if_neg fun h => e h.symm]; grind
        rw [rsum_congr fun g _ => inner g, rsum_comm]
        exact rsum_congr fun s _ => by rw [wt, rsum_mul]
      rw [swap, ← rsum_mul]
      refine rsum_le fun s _ => ?_
      have := Rat.mul_le_mul_of_nonneg_left (here s.2.1.tail) (Rat.mul_nonneg c₀ (P₀ s))
      grind
  have split : rsum fam (fun g => g.2 * step x R nodes A K (.run g.1) c k (fun _ b => Φ b))
      = rsum fam (fun g => g.2 * onPart x A K g.1 c k (fun _ b => Φ b))
        + rsum fam (fun g => g.2 * rsum (nodes.filter (R g.1)) fun u => gapStep R A K g.1 u c k (fun _ b => Φ b)) := by
    rw [← rsum_add]
    exact rsum_congr fun g _ => by
      show g.2 * (onPart x A K g.1 c k _ + rsum _ _) = _
      grind
  have ones : rsum (splits [] A) (fun s => (fun _ => (1 : Rat)) s.2.1.slot * P s) = rsum (splits [] A) P :=
    rsum_congr fun s _ => by show (1 : Rat) * P s = P s; grind
  have cons' : HV (fun _ => 1) ls k (fun r => Φ (zeros A.length ++ r)) + rsum (splits [] A) P ≤ HV (fun _ => 1) (A :: ls) k Φ := by
    rw [← ones]; exact cons
  have total := Rat.mul_le_mul_of_nonneg_left cons' (rpow_nonneg cap₀ (t + c))
  rw [split]
  rw [rpow_add] at total on ⊢
  grind

theorem step_lgap (x₀ : ∀ r, 0 ≤ x r) (cap₀ : 0 ≤ cap) (A : List Arc) {ls : List (List Arc)} {K : Cont} (K₀ : K.Nonneg)
    (hr : K.LRun x cap ls) (hg : K.LGap cap ls) (orig : ∀ w, Bounded x cap ls (ext x A [(w, 1)]) 1) :
    (step x R nodes A K).LGap cap (A :: ls) := by
  intro w us c k Φ Φ₀ nodup
  let P (s : List Arc × Arc × List Arc) : Rat := HVpred (fun _ => 1) ls k (fun r => Φ (hot s.1 s.2.2 ++ r))
  have P₀ (s : List Arc × Arc × List Arc) : 0 ≤ P s := HVpred_nonneg one_nonneg ls k fun l => Φ₀ _
  have c₀ := rpow_nonneg cap₀ c
  have on := onPart_off (K := K) x₀ cap₀ A hr [(w, 1)] 0 c k Φ₀
    (fun g h => by obtain rfl := List.mem_singleton.1 h; show (0 : Rat) ≤ 1; decide) (orig w)
  rw [Nat.zero_add] at on
  have on' : onPart x A K w c k (fun _ b => Φ b) ≤ rpow cap c * HV (fun _ => 1) ls k (fun r => Φ (zeros A.length ++ r)) := by
    have e : rsum [(w, (1 : Rat))] (fun g => g.2 * onPart x A K g.1 c k (fun _ b => Φ b)) = onPart x A K w c k (fun _ b => Φ b) := by
      show (1 : Rat) * onPart x A K w c k _ + 0 = _; grind
    rw [← e]; exact on
  have gap := gapStep_off (R := R) cap₀ A hg w nodup c k Φ₀
  have gap' : rsum us (fun u => gapStep R A K w u c k (fun _ b => Φ b)) ≤ rpow cap c * rsum (splits [] A) P := by
    refine Rat.le_trans gap (Rat.mul_le_mul_of_nonneg_left (rsum_le fun s _ => ?_) c₀)
    split
    · exact Rat.le_refl
    · exact P₀ s
  have o₀ := onPart_nonneg x₀ A K₀ w c k (Ψ := fun _ b => Φ b) fun a b => Φ₀ _
  have arrived : rsum us (fun u => if u = w then onPart x A K w c k (fun _ b => Φ b) else 0) ≤ onPart x A K w c k (fun _ b => Φ b) :=
    rsum_one_le nodup w (fun u => u = w) (fun a _ h => h) o₀
  have cons := HV_cons one_nonneg A ls k Φ₀
  have ones : rsum (splits [] A) (fun s => (fun _ => (1 : Rat)) s.2.1.slot * P s) = rsum (splits [] A) P :=
    rsum_congr fun s _ => by show (1 : Rat) * P s = P s; grind
  have cons' : HV (fun _ => 1) ls k (fun r => Φ (zeros A.length ++ r)) + rsum (splits [] A) P ≤ HV (fun _ => 1) (A :: ls) k Φ := by
    rw [← ones]; exact cons
  have total := Rat.mul_le_mul_of_nonneg_left cons' c₀
  refine Rat.le_trans (rsum_le (g := fun u => (if u = w then onPart x A K w c k (fun _ b => Φ b) else 0)
    + gapStep R A K w u c k (fun _ b => Φ b)) fun u _ => ?_) ?_
  · have g₀ := gapStep_nonneg (R := R) A K₀ w u c k (Ψ := fun _ b => Φ b) fun a b => Φ₀ _
    show (if w = u then onPart x A K u c k _ else gapStep R A K w u c k _) ≤ _
    by_cases e : w = u
    · rw [if_pos e, if_pos e.symm, e]; grind
    · rw [if_neg e, if_neg fun h => e h.symm]; grind
  · rw [rsum_add]; grind

theorem base_lrun (cap₀ : 0 ≤ cap) : (base fin).LRun x cap [] := by
  intro fam t c k Φ Φ₀ ω₀ bounded
  rw [HV_nil]
  have b₀ : 0 ≤ ind (0 = c) * (ind (0 = k) * Φ []) :=
    Rat.mul_nonneg (ind_nonneg _) (Rat.mul_nonneg (ind_nonneg _) (Φ₀ _))
  refine Rat.le_trans (rsum_le (g := fun g => ind (0 = c) * (ind (0 = k) * Φ []) * (if g.1 = fin then g.2 else 0))
    fun g hg => ?_) ?_
  · show g.2 * (if _ then Φ [] else 0) ≤ _
    have p := Rat.mul_nonneg b₀ (ω₀ g hg)
    split
    · next h =>
      have f : g.1 = fin := beq_iff_eq.1 h.2.2
      rw [if_pos f, ind_true h.1.symm, ind_true h.2.1.symm]; grind
    · split <;> grind
  · rw [rsum_mul]
    have w := Rat.mul_le_mul_of_nonneg_left (bounded fin) b₀
    have r₀ := rpow_nonneg cap₀ (t + c)
    have k₀ : 0 ≤ ind (0 = k) * Φ [] := Rat.mul_nonneg (ind_nonneg _) (Φ₀ _)
    have p := Rat.mul_nonneg r₀ k₀
    show _ * wt fam fin ≤ _
    by_cases hc : 0 = c
    · subst hc; rw [ind_true rfl] at w; rw [ind_true rfl]; rw [Nat.add_zero] at *; grind
    · rw [ind_false hc]; grind

theorem base_lgap (cap₀ : 0 ≤ cap) : (base fin).LGap cap [] := by
  intro w us c k Φ Φ₀ nodup
  rw [HV_nil]
  by_cases h : c = 0 ∧ k = 0
  · obtain ⟨rfl, rfl⟩ := h
    rw [ind_true rfl]
    have one := rsum_one_le nodup w (fun u => final fin (.gap w u) = true) (fun u _ h => by
      simp only [final, Bool.and_eq_true, beq_iff_eq] at h
      exact h.1.symm) (Φ₀ [])
    have same : rsum us (fun u => base fin (.gap w u) 0 0 (fun _ b => Φ b))
        = rsum us fun u => if final fin (.gap w u) = true then Φ [] else 0 :=
      rsum_congr fun u _ => by
        show (if 0 = 0 ∧ 0 = 0 ∧ final fin (.gap w u) = true then Φ [] else 0) = _
        by_cases f : final fin (.gap w u) = true
        · rw [if_pos f, if_pos ⟨rfl, rfl, f⟩]
        · rw [if_neg f, if_neg fun h => f h.2.2]
    rw [same]
    show _ ≤ 1 * (1 * Φ [])
    grind
  · have z : rsum us (fun u => base fin (.gap w u) c k (fun _ b => Φ b)) = 0 :=
      (rsum_congr fun u _ => if_neg fun h' => h ⟨h'.1, h'.2.1⟩).trans (rsum_zero us)
    rw [z]
    exact Rat.mul_nonneg (rpow_nonneg cap₀ c) (Rat.mul_nonneg (ind_nonneg _) (Φ₀ _))

end

section
variable {x : Nat → Rat} {R : Nat → Nat → Bool} {nodes : List Nat} {fin : Nat} {cap : Rat}

theorem J_off (x₀ : ∀ r, 0 ≤ x r) (cap₀ : 0 ≤ cap) (nodup : nodes.Nodup) {ls : List (List Arc)}
    (bounded : AllBounded x cap ls) : (J x R nodes fin ls).LRun x cap ls ∧ (J x R nodes fin ls).LGap cap ls := by
  induction ls with
  | nil => exact ⟨base_lrun cap₀, base_lgap cap₀⟩
  | cons A ls ih =>
    obtain ⟨hr, hg⟩ := ih bounded.2
    exact ⟨step_lrun x₀ cap₀ nodup A hr hg, step_lgap x₀ cap₀ A (J_nonneg x₀ ls) hr hg bounded.1⟩

theorem wt_one (w v : Nat) : wt [(w, 1)] v ≤ 1 := by
  show (if w = v then (1 : Rat) else 0) + 0 ≤ 1
  split <;> grind

theorem bounded_start {ls : List (List Arc)} (bounded : AllBounded x cap ls) (w : Nat) : Bounded x cap ls [(w, 1)] 0 := by
  cases ls with
  | nil => exact wt_one w
  | cons A ls => exact ⟨wt_one w, bounded.1 w⟩

/-- **The pairs of a slab.**  Every arc flips what lies between the potentials of its ends, and the sums over the paths
are bounded by the powers of `cap`.  `τ` charges what a pattern flips, and of two values that differ by what lies between
the potentials of the two ends, the charges make up `e`.  Then `e`, counted for every set of `c` arcs on a path with `k`
other arcs, is at most the charge of the patterns with `c` slots on, next to `cap ^ c` times the charge of the patterns
with `k` slots on. -/
theorem pairs (x₀ : ∀ r, 0 ≤ x r) (cap₀ : 0 ≤ cap) (nodup : nodes.Nodup) {name pot : Nat → Nat} {ls : List (List Arc)}
    (arcs : ∀ A ∈ ls, ∀ a ∈ A, name a.slot = pot a.tail ^^^ pot a.head) (bounded : AllBounded x cap ls) (start c k : Nat)
    {τ : Nat → Rat} {e : Rat} (τ₀ : ∀ v, 0 ≤ τ v) (pair : ∀ v, e ≤ τ v + τ (v ^^^ (pot start ^^^ pot fin))) :
    e * J x R nodes fin ls (.run start) c k (fun _ _ => 1)
      ≤ HV x ls c (fun a => τ (Line.flips name (slots ls) a))
        + rpow cap c * HV (fun _ => 1) ls k (fun b => τ (Line.flips name (slots ls) b)) := by
  have scale := J_scale (x := x) (R := R) (nodes := nodes) (fin := fin) ls (.run start) c k e (fun _ _ => 1)
  have valid := J_valid (R := R) (nodes := nodes) (fin := fin) x₀ arcs (.run start) c k (fun _ _ => e * 1)
    (fun a b => τ (Line.flips name (slots ls) a) + τ (Line.flips name (slots ls) b)) fun a b h => by
      have other : Line.flips name (slots ls) b = Line.flips name (slots ls) a ^^^ (pot start ^^^ pot fin) := by
        show _ = _ ^^^ (pot (Mode.node (.run start)) ^^^ pot fin)
        rw [← h, ← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]
      rw [other, Rat.mul_one]; exact pair _
  have add := J_add (x := x) (R := R) (nodes := nodes) (fin := fin) ls (.run start) c k
    (fun a _ => τ (Line.flips name (slots ls) a)) (fun _ b => τ (Line.flips name (slots ls) b))
  have on := (J_on (R := R) (fin := fin) x₀ nodup ls).1 start c k (fun a => τ (Line.flips name (slots ls) a)) fun l => τ₀ _
  have off := (J_off (R := R) (fin := fin) x₀ cap₀ nodup bounded).1 [(start, 1)] 0 c k
    (fun b => τ (Line.flips name (slots ls) b)) (fun l => τ₀ _)
    (fun g h => by obtain rfl := List.mem_singleton.1 h; show (0 : Rat) ≤ 1; decide) (bounded_start bounded start)
  have single : rsum [(start, (1 : Rat))] (fun g => g.2 * J x R nodes fin ls (.run g.1) c k
      (fun _ b => τ (Line.flips name (slots ls) b)))
      = J x R nodes fin ls (.run start) c k (fun _ b => τ (Line.flips name (slots ls) b)) := by
    show (1 : Rat) * _ + 0 = _; grind
  rw [single, Nat.zero_add] at off
  rw [scale] at valid
  rw [add] at valid
  grind

end

/-! ## The window of a slab -/

/-- A listed pattern is shown: the selection `sel` says which patterns are listed. -/
noncomputable def listed (es : List Entry) (rs : List Nat) (sel : List Bool → Rat) (o : Draw) : Rat :=
  rsum (Line.all rs.length) fun bs => sel bs * Line.shown es rs bs o

/-- The probability of the listed patterns. -/
noncomputable def mass (π : Nat → Nat → Rat) (es : List Entry) (rs : List Nat) (sel : List Bool → Rat) : Rat :=
  rsum (Line.all rs.length) fun bs => sel bs * Line.prob π es rs bs

section
variable {E : (Draw → Rat) → Rat} {π : Nat → Nat → Rat} {den : Nat} {S : Draw → Nat} {name : Nat → Nat}
  {es : List Entry} {rs : List Nat}

/-- **The window of any patterns of slots.**  `Bad` tells from what is seen whether the decoder fails, and it does so for
one of any two runs that differ in the observable alone.  If the listed patterns, with their probabilities, are charged
at least `f * e` by every charge `τ` of what a pattern flips, whose values at two numbers that differ in the observable
alone make up `e`, then `f` is a floor of the window. -/
theorem window (hE : Draws E π) {Bad : Nat → Prop} (pair : ∀ v, 1 ≤ ind (Bad v) + ind (Bad (v ^^^ 1)))
    (ok : ∀ e ∈ es, e.Ok den π S name) (distinct : Entry.Distinct es) (nodup : rs.Nodup) {sel : List Bool → Rat}
    (sel₀ : ∀ bs, 0 ≤ sel bs) (sel₁ : ∀ bs, sel bs ≤ 1) {f : Rat}
    (hf : ∀ (τ : Nat → Rat) (e : Rat), (∀ v, 0 ≤ τ v) → (∀ v, e ≤ τ v + τ (v ^^^ 1)) →
      f * e ≤ rsum (Line.all rs.length) fun bs => sel bs * (Line.prob π es rs bs * τ (Line.flips name rs bs))) :
    Floor E (fun o => Bad (S o)) (Line.ops es rs) (listed es rs sel) f (mass π es rs sel) where
  nonneg o := rsum_nonneg fun bs _ => Rat.mul_nonneg (sel₀ bs) (Line.shown_nonneg (Line.good_of ok) rs bs o)
  le_one o := by
    refine Rat.le_trans (rsum_le fun bs _ => ?_) (Line.shown_sum_le (Line.good_of ok) rs o)
    have := Rat.mul_le_mul_of_nonneg_right (sel₁ bs) (Line.shown_nonneg (Line.good_of ok) rs bs o)
    rwa [Rat.one_mul] at this
  inside j hj := fun o k => by
    show rsum _ _ = rsum _ _
    exact rsum_congr fun bs _ => by rw [Line.shown_skips hj bs o k]
  mass G _ hG := by
    have form : (fun o => listed es rs sel o * G o) = fun o =>
        rsum (Line.all rs.length) fun bs => sel bs * (Line.shown es rs bs o * G o) := funext fun o => by
      rw [listed, ← rsum_mul_right]; exact rsum_congr fun bs _ => Rat.mul_assoc _ _ _
    rw [form, hE.sum, mass, ← rsum_mul_right]
    exact le_of_eq (rsum_congr fun bs _ => by rw [hE.mul, Line.shown_expect hE distinct nodup bs hG, Rat.mul_assoc])
  floor G G₀ hG := by
    let τ (v : Nat) : Rat := E fun o => ind (Bad (S (o.clear (Line.ops es rs)) ^^^ v)) * G o
    have skips (v : Nat) : ∀ j ∈ Line.ops es rs, Skips (fun o => ind (Bad (S (o.clear (Line.ops es rs)) ^^^ v)) * G o) j :=
      fun j hj => Skips.mul (fun o k => by show ind _ = ind _; rw [Draw.clear_set o hj]) (hG j hj)
    have form : (fun o => ind (Bad (S o)) * (listed es rs sel o * G o)) = fun o =>
        rsum (Line.all rs.length) fun bs => sel bs * (Line.shown es rs bs o
          * (ind (Bad (S (o.clear (Line.ops es rs)) ^^^ Line.flips name rs bs)) * G o)) := funext fun o => by
      rw [listed, ← rsum_mul_right, ← rsum_mul]
      refine rsum_congr fun bs _ => ?_
      by_cases z : Line.shown es rs bs o = 0
      · rw [z]; grind
      · rw [← Line.shown_sees ok distinct nodup bs z]; grind
    have sum : (E fun o => ind (Bad (S o)) * (listed es rs sel o * G o))
        = rsum (Line.all rs.length) fun bs => sel bs * (Line.prob π es rs bs * τ (Line.flips name rs bs)) := by
      rw [form, hE.sum]
      exact rsum_congr fun bs _ => by rw [hE.mul, Line.shown_expect hE distinct nodup bs (skips _)]
    rw [sum]
    refine hf τ (E G) (fun v => hE.nonneg fun o => Rat.mul_nonneg (ind_nonneg _) (G₀ o)) fun v => ?_
    show E G ≤ (E fun o => ind (Bad (S (o.clear (Line.ops es rs)) ^^^ v)) * G o)
      + E fun o => ind (Bad (S (o.clear (Line.ops es rs)) ^^^ (v ^^^ 1))) * G o
    rw [← hE.add]
    refine hE.mono fun o => ?_
    have := Rat.mul_le_mul_of_nonneg_right (pair (S (o.clear (Line.ops es rs)) ^^^ v)) (G₀ o)
    rw [← Nat.xor_assoc]; grind

end

theorem length_slots (ls : List (List Arc)) : (slots ls).length = width ls := by
  induction ls with
  | nil => rfl
  | cons A ls ih => show (A.map (·.slot) ++ slots ls).length = width ls + A.length; rw [List.length_append, List.length_map, ih]; omega

theorem pick_ones (rs : List Nat) (bs : List Bool) : Line.pick (rs.map fun _ => (1 : Rat)) bs = 1 := by
  induction rs generalizing bs with
  | nil => rfl
  | cons r rs ih =>
    show (if bs.headD false then (1 : Rat) else 1) * Line.pick (rs.map fun _ => (1 : Rat)) bs.tail = 1
    rw [ih]; split <;> grind

theorem arith {q e N A B B' : Rat} (h₁ : q * (e * N) ≤ q * (A + B)) (h₂ : q * B ≤ q * B') : q * N * e ≤ q * A + q * B' := by
  grind

/-- The patterns of a slab that are listed: `c` slots are on, or `k` slots are on. -/
noncomputable def sel (c k : Nat) (bs : List Bool) : Rat := ind (Line.cnt bs = c) + ind (Line.cnt bs = k)

section
variable {E : (Draw → Rat) → Rat} {π : Nat → Nat → Rat} {den : Nat} {S : Draw → Nat} {name : Nat → Nat}
  {es : List Entry} {x u : Nat → Rat} {R : Nat → Nat → Bool} {nodes : List Nat}

/-- **The window of a slab.**  The slots are the arcs of the layers of a graph, and every arc flips what lies between the
potentials of its ends; the potentials of `start` and of `fin` differ in the observable alone.  No `x` is below `low`.  The
values `x'` are at most the `x`, and the sums of their products over the paths between any two nodes are at most the powers
of `cap`.  If `c` values of `cap` multiply to at most what `k` values of `low` multiply to, then the floor of the window
that lists the patterns with `c` or with `k` slots on is at least `quiet` times the sum, over the sets of `c` arcs on a
path from `start` to `fin` that has `k` other arcs, of the products of their `x'`: that sum is the value of the
enumeration `J`. -/
theorem floor (hE : Draws E π) {Bad : Nat → Prop} (pair : ∀ v, 1 ≤ ind (Bad v) + ind (Bad (v ^^^ 1)))
    (ok : ∀ e ∈ es, e.Ok den π S name) (distinct : Entry.Distinct es) (rates : Line.Rates π es x u)
    {ls : List (List Arc)} (nodup : (slots ls).Nodup) (nodes_nodup : nodes.Nodup) {pot : Nat → Nat}
    (arcs : ∀ A ∈ ls, ∀ a ∈ A, name a.slot = pot a.tail ^^^ pot a.head) {start fin : Nat}
    (logical : pot start ^^^ pot fin = 1) {x' : Nat → Rat} {cap low : Rat} (low₀ : 0 ≤ low) (cap₀ : 0 ≤ cap)
    (x'₀ : ∀ r, 0 ≤ x' r) (capped : ∀ r ∈ slots ls, low ≤ x r ∧ x' r ≤ x r) (bounded : AllBounded x' cap ls)
    {c k : Nat} (ne : c ≠ k) (dominated : rpow cap c ≤ rpow low k) :
    Floor E (fun o => Bad (S o)) (Line.ops es (slots ls)) (listed es (slots ls) (sel c k))
      (Line.quiet u (slots ls) * J x' R nodes fin ls (.run start) c k (fun _ _ => 1)) (mass π es (slots ls) (sel c k)) := by
  have q₀ := Line.quiet_nonneg rates.u_nonneg (slots ls)
  have below (bs : List Bool) : Line.quiet u (slots ls) * Line.pick ((slots ls).map x') bs ≤ Line.prob π es (slots ls) bs :=
    Rat.le_trans (Rat.mul_le_mul_of_nonneg_left (Line.pick_mono (fun r hr => ⟨x'₀ r, (capped r hr).2⟩) bs) q₀)
      (Line.le_prob rates (slots ls) bs)
  refine window hE pair ok distinct nodup (fun bs => Rat.add_nonneg (ind_nonneg _) (ind_nonneg _)) (fun bs => ?_) ?_
  · show ind (Line.cnt bs = c) + ind (Line.cnt bs = k) ≤ 1
    by_cases a : Line.cnt bs = c
    · rw [ind_true a, ind_false (fun h => ne (a.symm.trans h))]; grind
    · rw [ind_false a]; have := ind_le_one (Line.cnt bs = k); grind
  · intro τ e τ₀ hp
    have P := pairs (R := R) (fin := fin) x'₀ cap₀ nodes_nodup arcs bounded start c k τ₀
      (by rw [logical]; exact hp)
    have H₀ : 0 ≤ HV (fun _ => 1) ls k (fun b => τ (Line.flips name (slots ls) b)) := HV_nonneg one_nonneg ls k fun l => τ₀ _
    have h₁ := Rat.mul_le_mul_of_nonneg_left P q₀
    have h₂ := Rat.mul_le_mul_of_nonneg_left (Rat.mul_le_mul_of_nonneg_right dominated H₀) q₀
    have sum : Line.quiet u (slots ls) * HV x' ls c (fun a => τ (Line.flips name (slots ls) a))
        + Line.quiet u (slots ls) * (rpow low k * HV (fun _ => 1) ls k (fun b => τ (Line.flips name (slots ls) b)))
        ≤ rsum (Line.all (slots ls).length) fun bs =>
          sel c k bs * (Line.prob π es (slots ls) bs * τ (Line.flips name (slots ls) bs)) := by
      rw [length_slots, HV, HV, ← rsum_mul, ← rsum_mul, ← rsum_mul, ← rsum_add]
      refine rsum_le fun bs hbs => ?_
      have len : bs.length = ((slots ls).map x).length := by rw [List.length_map, length_slots]; exact length_of_mem hbs
      have t₀ := τ₀ (Line.flips name (slots ls) bs)
      have b₁ := Rat.mul_le_mul_of_nonneg_right (below bs) t₀
      have down := Line.le_pick (v := (slots ls).map x) low₀ (fun y hy => by
        obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hy; exact (capped r hr).1) (bs := bs) len
      rw [pick_ones]
      unfold sel
      by_cases a : Line.cnt bs = c
      · rw [ind_true a, ind_false (fun h => ne (a.symm.trans h))]; grind
      · rw [ind_false a]
        by_cases b : Line.cnt bs = k
        · rw [ind_true b]
          rw [b] at down
          have b₂ := Rat.mul_le_mul_of_nonneg_right
            (Rat.le_trans (Rat.mul_le_mul_of_nonneg_left down q₀) (Line.le_prob rates (slots ls) bs)) t₀
          grind
        · rw [ind_false b]; grind
    exact Rat.le_trans (arith h₁ h₂) sum

end

end Trellis
end LerProof
