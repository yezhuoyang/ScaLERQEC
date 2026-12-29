import LerProof.TwoLayers
import LerProof.OneEvent
import DecoderProof.ColorLayers
/-!
# Both ends for the decoder for color codes, from the sum over all syndromes

The program places each detector at three nodes of its graph (`Color.stands`).  Its promise, `Color.Chosen`, is about the lightest sets of its six matchings.
`read` says which detector of the circuit is which one of the program, where the colors take turns: 0, 1, 2, 0, 1, 2, ….

The detectors come in two layers that no edge connects.  For each layer the kernel goes through all syndromes and finds the lightest sets (`Layers`).  Two
syndromes for which they weigh and flip the same are of one kind, so few kinds are left, and the possible answers for two kinds stand in a table (`Layers.possible`).
-/
namespace LerProof
open DecoderProof DecoderProof.IR DecoderProof.IR.Named

/-- The same program, which gets `f s` in place of `s`. -/
def copied (P : IR.Decoder Unit) (f : Nat → Nat) : IR.Decoder Unit := { P with start := fun s w => P.start (f s) w }

/-- The nodes that fire: detector `i` fires those in the mask `M[i]`. -/
def nodes : List Nat → Nat → Nat
  | [], _ => 0
  | m :: M, s => Nat.xor (bif Nat.beq (s % 2) 1 then m else 0) (nodes M (s / 2))

/-- The program for color codes, with the tables for the graph `B` in its memory, and so many turns for its loops.  It gets `read s`. -/
def colorProgram (M : Plan) (B : Board) (turns : Nat) (p : Stmt) (read : Nat → Nat) : IR.Decoder Unit := copied (tabled M B turns p).promising read

/-- What this program answers. -/
def color (M : Plan) (B : Board) (turns : Nat) (p : Stmt) (read : Nat → Nat) (s : Nat) : Option Nat := (tabled M B turns p).decoder (read s)

/-- `c` is what a lightest second set flips, for a color whose second set is not heavier than that of any color, where the nodes `t` fire. -/
def chosenAnswer (B : Board) (t : Nat) (c : Option Nat) : Prop := ∃ w o, Color.Chosen B t 3 w o ∧ c = some o

section
variable [Named.Limits]

/-- What is asked of the program and of the graph, as for `blossom`. -/
structure Colors (M : Plan) (B : Board) (turns : Nat) (p : Stmt) : Prop where
  good : B.Good
  planned : Named.Color.Planned M p
  pairs : B.Pairs
  turning : ∃ n, Named.Color.cmd.turning = some n ∧ n.val B ≤ turns
  sound : (tabled M B turns p).sound = true
  sized : (tabled M B turns p).sized = true

variable {M : Plan} {B : Board} {turns : Nat} {p : Stmt} {read : Nat → Nat} {copies : List Nat}

theorem color_computes (h : Colors M B turns p) : Computes (colorProgram M B turns p read) (fun _ => ()) (color M B turns p read) :=
  fun _ _ => Tabled.answers_iff h.sound h.sized

/-- **What the program promises**, one triple for all syndromes for which its six matchings fit. -/
theorem color_spec (h : Colors M B turns p) :
    Promises (colorProgram M B turns p read) (fun s => read s < 2 ^ B.detectors ∧ Color.Fits B cap (Color.stands (read s) B.detectors))
      fun s => chosenAnswer B (Color.stands (read s) B.detectors) := by
  intro s ⟨low, fits⟩ _
  have := h.good
  obtain ⟨n, turning, enough⟩ := h.turning
  have partly := (tabled M B turns p).promising.proved_iff.1 ⟨Tabled.always h.sound h.sized B.detectors, Color.chosen h.planned h.pairs h.sound h.sized⟩ _ low ()
  obtain ⟨_, ⟨t, ends, _⟩, _⟩ := Color.answered h.planned h.pairs turning enough h.sound h.sized fits
  exact ⟨.weaken (fun _ => id) partly fun _ ⟨w, chosen⟩ => ⟨w, _, chosen, rfl⟩, .inr (ends_iff.1 fun _ e => e ▸ ⟨t, ends, trivial⟩)⟩
end

/-! ## All syndromes of two layers -/

theorem nodes_xor : ∀ (M : List Nat) (s t : Nat), nodes M (s ^^^ t) = nodes M s ^^^ nodes M t
  | [], _, _ => (Nat.xor_self 0).symm
  | m :: M, s, t => by
    show (bif Nat.beq ((s ^^^ t) % 2) 1 then m else 0) ^^^ nodes M ((s ^^^ t) / 2) = ((bif Nat.beq (s % 2) 1 then m else 0) ^^^ nodes M (s / 2)) ^^^ ((bif Nat.beq (t % 2) 1 then m else 0) ^^^ nodes M (t / 2))
    rw [show (s ^^^ t) / 2 = s / 2 ^^^ t / 2 from Nat.xor_div_two, nodes_xor M, show ∀ a b c d : Nat, a ^^^ b ^^^ (c ^^^ d) = a ^^^ c ^^^ (b ^^^ d) from fun a b c d => by
      rw [Nat.xor_assoc, Nat.xor_assoc, ← Nat.xor_assoc b, Nat.xor_comm b c, Nat.xor_assoc]]
    congr 1
    have : (s ^^^ t) % 2 = s % 2 ^^^ t % 2 := Nat.xor_mod_two_pow (n := 1)
    rcases Nat.mod_two_eq_zero_or_one s with a | a <;> rcases Nat.mod_two_eq_zero_or_one t with b | b <;> rw [this, a, b]
    · exact (Nat.xor_self 0).symm
    · exact (Nat.zero_xor m).symm
    · exact (Nat.xor_zero m).symm
    · exact (Nat.xor_self m).symm

theorem stands_xor (s t n : Nat) : Color.stands (s ^^^ t) n = Color.stands s n ^^^ Color.stands t n := Nat.eq_of_testBit_eq fun v => by
  rw [Nat.testBit_xor, Color.stands_bit, Color.stands_bit, Color.stands_bit, Color.standing, Color.standing, Color.standing, Nat.testBit_xor]
  generalize decide (v < n) = a; generalize decide (if v % 8 < 3 then v % 8 ≠ v / 8 % 3 else v % 8 = v / 8 % 3 + 4) = b
  cases a <;> cases b <;> cases s.testBit (v / 8) <;> cases t.testBit (v / 8) <;> rfl

private theorem linear {f g : Nat → Nat} (hf : ∀ s t, f (s ^^^ t) = f s ^^^ f t) (hg : ∀ s t, g (s ^^^ t) = g s ^^^ g t) :
    ∀ {n : Nat}, (∀ i < n, f (2 ^ i) = g (2 ^ i)) → ∀ s < 2 ^ n, f s = g s
  | 0, _, s, hs => by
    obtain rfl : s = 0 := by simpa using hs
    have zero {f : Nat → Nat} (hf : ∀ s t, f (s ^^^ t) = f s ^^^ f t) : f 0 = 0 := by have := hf 0 0; rwa [Nat.xor_self, Nat.xor_self] at this
    rw [zero hf, zero hg]
  | n + 1, h, s, hs => by
    have ih := linear hf hg (n := n) fun i hi => h i (Nat.lt_succ_of_lt hi)
    by_cases b : s < 2 ^ n
    · exact ih s b
    · have low : s ^^^ 2 ^ n < 2 ^ n := by
        refine Nat.lt_pow_two_of_testBit _ fun i hi => ?_
        rw [Nat.testBit_xor, Nat.testBit_two_pow]
        by_cases e : n = i
        · subst e
          have : s.testBit n = true := by
            cases q : s.testBit n with
            | true => rfl
            | false => exact absurd (Nat.lt_pow_two_of_testBit _ fun i hi => by
                by_cases e : n = i
                · exact e ▸ q
                · exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hs (Nat.pow_le_pow_right (by decide) (by omega)))) b
          simp [this]
        · have : s < 2 ^ i := Nat.lt_of_lt_of_le hs (Nat.pow_le_pow_right (by decide) (by omega))
          simp [e, Nat.testBit_lt_two_pow this]
      have back : s = (s ^^^ 2 ^ n) ^^^ 2 ^ n := by rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
      rw [back, hf, hg, ih _ low, h n (Nat.lt_succ_self n)]

/-- What the program sees of the detectors in `sel`: it places each one at the nodes in the mask `copies[i]`. -/
def Placing (B : Board) (read : Nat → Nat) (copies sel : List Nat) : Prop :=
  ∀ s, s &&& scope sel = s → read s < 2 ^ B.detectors ∧ Color.stands (read s) B.detectors = nodes copies s

/-- It is enough to look at each detector alone. -/
theorem placing {B : Board} {read : Nat → Nat} {copies sel : List Nat} (n : Nat) (xor : ∀ s t, read (s ^^^ t) = read s ^^^ read t) (low : scope sel < 2 ^ n)
    (small : ∀ s < 2 ^ n, read s < 2 ^ B.detectors) (each : ((List.range n).all fun i => Nat.beq (Color.stands (read (2 ^ i)) B.detectors) (nodes copies (2 ^ i))) = true) :
    Placing B read copies sel := fun s inside => by
  have hs : s < 2 ^ n := inside ▸ Nat.lt_of_le_of_lt Nat.and_le_right low
  exact ⟨small s hs, linear (f := fun s => Color.stands (read s) B.detectors) (fun s t => by show Color.stands (read (s ^^^ t)) _ = Color.stands (read s) _ ^^^ Color.stands (read t) _; rw [xor, stands_xor]) (nodes_xor copies)
    (fun i hi => Nat.eq_of_beq_eq_true (List.all_eq_true.1 each i (List.mem_range.2 hi))) s hs⟩

/-- The detectors that fired, if the detectors `sel` look like `v`. -/
def placed : List Nat → Nat → Nat
  | [], _ => 0
  | d :: sel, v => Nat.xor (bif Nat.beq (v % 2) 1 then 2 ^ d else 0) (placed sel (v / 2))

private theorem select_cons (d : Nat) (sel : List Nat) (s : Nat) : select (d :: sel) s = (s.testBit d).toNat + 2 * select sel s := by
  show s >>> d % 2 + 2 * select sel s = _
  rw [Nat.shiftRight_eq_div_pow, Nat.toNat_testBit]

/-- These are the detectors of `sel` in the syndrome. -/
theorem placed_select {s : Nat} : ∀ {sel : List Nat}, sel.Nodup → placed sel (select sel s) = s &&& scope sel
  | [], _ => (Nat.and_zero _).symm
  | d :: sel, once => by
    obtain ⟨new, once⟩ := List.nodup_cons.1 once
    have ih := placed_select (s := s) once
    have low : select (d :: sel) s % 2 = (s.testBit d).toNat := by rw [select_cons]; have := Bool.toNat_lt (s.testBit d); omega
    have half : select (d :: sel) s / 2 = select sel s := by rw [select_cons]; have := Bool.toNat_lt (s.testBit d); omega
    rw [placed, low, half, ih]
    refine Nat.eq_of_testBit_eq fun i => ?_
    show ((bif Nat.beq (s.testBit d).toNat 1 then 2 ^ d else 0) ^^^ (s &&& scope sel)).testBit i = _
    have bit : ∀ b : Bool, (bif Nat.beq b.toNat 1 then 2 ^ d else 0) = if b then 2 ^ d else 0 := by intro b; cases b <;> rfl
    rw [bit, Nat.testBit_xor, Nat.testBit_and, Nat.testBit_and]
    have mem : (scope (d :: sel)).testBit i = (decide (d = i) || (scope sel).testBit i) := by
      show (Nat.lor (Nat.shiftLeft 1 d) (scope sel)).testBit i = _
      show (1 <<< d ||| scope sel).testBit i = _
      rw [Nat.testBit_or, Nat.one_shiftLeft, Nat.testBit_two_pow]
    rw [mem]
    by_cases e : d = i
    · subst e
      have : (scope sel).testBit d = false := by cases q : (scope sel).testBit d; rfl; exact absurd (testBit_scope.1 q) new
      rw [this]
      cases s.testBit d <;> simp
    · cases s.testBit d <;> simp [e]

/-- Kind `i` of a list. -/
def kindOf (kinds : List Color.Kind) (i : Nat) : Color.Kind := kinds.getD i ([], [], [])

/-- **The check for one layer**: for each syndrome, from `v` on, what can be found is in the list of its kind, and its nodes are in `M`. -/
noncomputable def Color.every (I J : Finder) (m n top : Nat) (f g : Nat × Nat × Nat) (sel copies : List Nat) (M : Nat) (kinds : List Color.Kind) : List Nat → List Color.Hint → Nat → Bool :=
  List.rec (fun _ _ => true) fun i _ ih H v => List.rec false (fun h H _ => forced (nodes copies (placed sel v)) fun s =>
    Bool.rec false (Bool.rec false (forced (Nat.succ v) (ih H)) (Nat.beq (Nat.land s M) s)) (Color.knows I J m n top f g s h (kindOf kinds i))) H

theorem Color.every_cons {I J : Finder} {m n top : Nat} {f g : Nat × Nat × Nat} {sel copies : List Nat} {M : Nat} {kinds : List Color.Kind} {i : Nat} {T : List Nat} {h : Color.Hint} {H : List Color.Hint}
    {v : Nat} : Color.every I J m n top f g sel copies M kinds (i :: T) (h :: H) v = true ↔ Color.knows I J m n top f g (nodes copies (placed sel v)) h (kindOf kinds i) = true ∧
      Nat.beq (nodes copies (placed sel v) &&& M) (nodes copies (placed sel v)) = true ∧ Color.every I J m n top f g sel copies M kinds T H (v + 1) = true := by
  have step : Color.every I J m n top f g sel copies M kinds (i :: T) (h :: H) v = forced (nodes copies (placed sel v)) fun s =>
      Bool.rec false (Bool.rec false (forced (Nat.succ v) (Color.every I J m n top f g sel copies M kinds T H)) (Nat.beq (Nat.land s M) s)) (Color.knows I J m n top f g s h (kindOf kinds i)) := rfl
  rw [step, forced_eq, forced_eq]
  refine ⟨fun h => ?_, fun ⟨a, b, c⟩ => ?_⟩
  · obtain ⟨a, h⟩ := Color.of_and h
    exact ⟨a, Color.of_and h⟩
  · rw [a]
    show (Bool.rec false _ (Nat.beq (nodes copies (placed sel v) &&& M) (nodes copies (placed sel v))) : Bool) = true
    rw [b]; exact c

/-- The syndromes in two parts, so that the kernel needs less memory. -/
theorem Color.every_append {I J : Finder} {m n top : Nat} {f g : Nat × Nat × Nat} {sel copies : List Nat} {M : Nat} {kinds : List Color.Kind} {T' : List Nat} {H' : List Color.Hint} :
    ∀ {T : List Nat} {H : List Color.Hint} {v : Nat}, T.length = H.length → Color.every I J m n top f g sel copies M kinds T H v = true →
      Color.every I J m n top f g sel copies M kinds T' H' (v + T.length) = true → Color.every I J m n top f g sel copies M kinds (T ++ T') (H ++ H') v = true
  | [], [], _, _, _, h => h
  | [], _ :: _, _, len, _, _ => nomatch len
  | _ :: _, [], _, len, _, _ => nomatch len
  | i :: T, h :: H, v, len, ok, more => by
    obtain ⟨a, b, ok⟩ := Color.every_cons.1 ok
    have rest := every_append (T := T) (H := H) (v := v + 1) (Nat.succ.inj len) ok (by rwa [List.length_cons, show v + (T.length + 1) = v + 1 + T.length by omega] at more)
    exact Color.every_cons.2 ⟨a, b, rest⟩

/-- The answers are bits. -/
def bits (kinds : List Color.Kind) : Bool :=
  kinds.all fun k => (k.1.all fun r => Nat.blt r.2 2) && (k.2.1.all fun r => Nat.blt r.2 2) && k.2.2.all fun r => Nat.blt r.2 2

/-- **What the kernel has checked** for two layers with the detectors `one` and `two`. -/
structure Layers [Named.Limits] (B : Board) (copies one two : List Nat) where
  first : Finder
  second : Finder
  n : Nat
  m : Nat
  top : Nat
  f : Nat × Nat × Nat
  g : Nat × Nat × Nat
  M : Nat
  M' : Nat
  kinds : List Color.Kind
  kinds' : List Color.Kind
  which : List Nat
  which' : List Nat
  hints : List Color.Hint
  hints' : List Color.Hint
  once : (one ++ two).Nodup
  first_right : (first.leaves.all fun r => decide (r.2 = B.around (Color.node B) r.1)) = true
  second_right : (second.leaves.all fun r => decide (r.2 = B.around B.flips r.1)) = true
  f_eq : f = (Color.mask 0 B.detectors, Color.mask 1 B.detectors, Color.mask 2 B.detectors)
  g_eq : g = (Color.mask 4 B.detectors, Color.mask 5 B.detectors, Color.mask 6 B.detectors)
  pos : 0 < m
  least : (B.graph.all fun g => Nat.ble m g.w) = true
  room : top ≤ n * m
  few : 4 * top ≤ cap * m
  light : 2 * top < long
  sides : Color.Sides B M M'
  low : M ||| M' < 2 ^ B.detectors
  length : which.length = 2 ^ one.length
  length' : which'.length = 2 ^ two.length
  bits : (LerProof.bits kinds && LerProof.bits kinds') = true
  every : Color.every first second m n top f g one copies M kinds which hints 0 = true
  every' : Color.every first second m n top f g two copies M' kinds' which' hints' 0 = true

/-- The possible answers for two kinds, as a set of bits. -/
def Color.code (k k' : Color.Kind) : Nat := scope (Color.join k k')

private theorem every_at {I J : Finder} {m n top M : Nat} {f g : Nat × Nat × Nat} {sel copies : List Nat} {kinds : List Color.Kind} : ∀ {T : List Nat} {H : List Color.Hint} {v i : Nat},
    Color.every I J m n top f g sel copies M kinds T H v = true → i < T.length → ∃ h,
      Color.knows I J m n top f g (nodes copies (placed sel (v + i))) h (kindOf kinds (T.getD i 0)) = true ∧ nodes copies (placed sel (v + i)) &&& M = nodes copies (placed sel (v + i))
  | [], _, _, _, _, lt => nomatch lt
  | _ :: _, [], _, _, h, _ => nomatch h
  | l :: T, h :: H, v, i, ok, lt => by
    obtain ⟨a, b, ok⟩ := Color.every_cons.1 ok
    cases i with
    | zero => exact ⟨h, a, Nat.eq_of_beq_eq_true b⟩
    | succ i =>
      have := every_at ok (Nat.lt_of_succ_lt_succ lt)
      rwa [show v + 1 + i = v + (i + 1) by omega] at this

private theorem tree_right {B : Board} {val : Nat → Nat} {T : Finder} (h : (T.leaves.all fun r => decide (r.2 = B.around val r.1)) = true) : T.Right B val :=
  fun r m => of_decide_eq_true (List.all_eq_true.1 h r m)

private theorem kind_bits {kinds : List Color.Kind} (h : bits kinds = true) (i : Nat) :
    (∀ r ∈ (kindOf kinds i).1, r.2 < 2) ∧ (∀ r ∈ (kindOf kinds i).2.1, r.2 < 2) ∧ ∀ r ∈ (kindOf kinds i).2.2, r.2 < 2 := by
  unfold kindOf
  rw [List.getD_eq_getElem?_getD]
  cases q : kinds[i]? with
  | none => exact ⟨nofun, nofun, nofun⟩
  | some k =>
    have := List.all_eq_true.1 h k (List.mem_of_getElem? q)
    simp only [Bool.and_eq_true, List.all_eq_true, Nat.blt_eq] at this
    exact ⟨this.1.1, this.1.2, this.2⟩

private theorem join_bits {k k' : Color.Kind} (h : (∀ r ∈ k.1, r.2 < 2) ∧ (∀ r ∈ k.2.1, r.2 < 2) ∧ ∀ r ∈ k.2.2, r.2 < 2)
    (h' : (∀ r ∈ k'.1, r.2 < 2) ∧ (∀ r ∈ k'.2.1, r.2 < 2) ∧ ∀ r ∈ k'.2.2, r.2 < 2) {c : Nat} (hc : c ∈ Color.join k k') : c < 2 := by
  have two {l l' : List (Nat × Nat)} (h : ∀ r ∈ l, r.2 < 2) (h' : ∀ r ∈ l', r.2 < 2) : ∀ r ∈ Color.both l l', r.2 < 2 := by
    intro r m
    obtain ⟨a, ha, m⟩ := List.mem_flatMap.1 m
    obtain ⟨b, hb, rfl⟩ := List.mem_map.1 m
    exact Nat.xor_lt_two_pow (n := 1) (h a ha) (h' b hb)
  obtain ⟨l, hl, m⟩ := List.mem_flatMap.1 hc
  obtain ⟨r, hr, rfl⟩ := List.mem_map.1 m
  have hr := (List.mem_filter.1 hr).1
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hl
  rcases hl with rfl | rfl | rfl
  · exact two h.1 h'.1 r hr
  · exact two h.2.1 h'.2.1 r hr
  · exact two h.2.2 h'.2.2 r hr

private theorem select_append (one two : List Nat) (s : Nat) : select (one ++ two) s = select one s + 2 ^ one.length * select two s := by
  induction one with
  | nil => show select two s = 0 + 1 * _; rw [Nat.zero_add, Nat.one_mul]
  | cons d one ih => rw [List.cons_append, select_cons, select_cons, ih, List.length_cons, Nat.pow_succ, Nat.mul_add, Nat.mul_comm (2 ^ one.length) 2, Nat.mul_assoc]; omega

section
variable [Named.Limits] {M : Plan} {B : Board} {turns : Nat} {p : Stmt} {read : Nat → Nat} {copies one two : List Nat}

/-- The table of the possible answers. -/
def Layers.possible (L : Layers B copies one two) : Nat → Bool := Syndromes.layered ([], [], []) Color.code one.length L.kinds L.kinds' L.which L.which'

/-- **For all syndromes of these detectors the matchings fit, and each chosen answer is in the table.** -/
theorem Layers.right [B.Good] (pairs : B.Pairs) (L : Layers B copies one two) {s : Nat} (inside : s &&& scope (one ++ two) = s) :
    Color.Fits B cap (nodes copies s) ∧ ∀ c, chosenAnswer B (nodes copies s) c → Syndromes.allowed (one ++ two) L.possible s c := by
  obtain ⟨once, once', apart⟩ := List.nodup_append.1 L.once
  have split : s = placed one (select one s) ^^^ placed two (select two s) := by
    rw [placed_select once, placed_select once']
    refine Nat.eq_of_testBit_eq fun i => ?_
    have h := congrArg (Nat.testBit · i) inside
    simp only [Nat.testBit_and] at h
    rw [Nat.testBit_xor, Nat.testBit_and, Nat.testBit_and]
    cases q : s.testBit i with
    | false => rfl
    | true =>
      rw [q, Bool.true_and] at h
      rw [Bool.true_and, Bool.true_and]
      cases a : (scope one).testBit i <;> cases b : (scope two).testBit i
      · have := testBit_scope.1 h
        rcases List.mem_append.1 this with m | m
        · rw [testBit_scope.2 m] at a; exact nomatch a
        · rw [testBit_scope.2 m] at b; exact nomatch b
      · rfl
      · rfl
      · exact absurd rfl (apart i (testBit_scope.1 a) i (testBit_scope.1 b))
  have least : ∀ e < B.graph.length, L.m ≤ B.weight e := fun e he => by
    have := Nat.le_of_ble_eq_true (List.all_eq_true.1 L.least _ (List.getElem_mem he))
    unfold Board.weight; rwa [List.getElem?_eq_getElem he]
  obtain ⟨h, ok, inA⟩ := every_at L.every (i := select one s) (by rw [L.length]; exact select_lt one s)
  obtain ⟨h', ok', inB⟩ := every_at L.every' (i := select two s) (by rw [L.length']; exact select_lt two s)
  rw [Nat.zero_add] at ok inA ok' inB
  have at1 := tree_right L.first_right
  have at2 := tree_right L.second_right
  have both := L.sides.join inA inB pairs L.pos least L.few L.light (Color.knows_sound at1 at2 L.pos least L.room L.f_eq L.g_eq ok)
    (Color.knows_sound at1 at2 L.pos least L.room L.f_eq L.g_eq ok')
  have sum : nodes copies s = nodes copies (placed one (select one s)) ^^^ nodes copies (placed two (select two s)) := by rw [← nodes_xor, ← split]
  rw [← sum] at both
  refine ⟨both.1, fun c ⟨w, o, chosen, eq⟩ => ⟨o, ?_, ?_, eq⟩⟩
  · obtain ⟨a, b⟩ := Bool.and_eq_true_iff.1 L.bits
    exact join_bits (kind_bits a _) (kind_bits b _) (both.2 w o chosen)
  · have bit : o < 2 := by
      obtain ⟨a, b⟩ := Bool.and_eq_true_iff.1 L.bits
      exact join_bits (kind_bits a _) (kind_bits b _) (both.2 w o chosen)
    have lt := select_lt one s
    unfold possible Syndromes.layered
    rw [Syndromes.look_eq, select_append, Nat.mod_eq_of_lt bit, show (o + 2 * (select one s + 2 ^ one.length * select two s)) / 2 = select one s + 2 ^ one.length * select two s by omega,
      show (o + 2 * (select one s + 2 ^ one.length * select two s)) % 2 = o by omega, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt lt, Nat.add_mul_div_left _ _ (Nat.two_pow_pos _),
      Nat.div_eq_of_lt lt, Nat.zero_add]
    exact testBit_scope.2 (both.2 w o chosen)

/-- **The program answers as the table says.** -/
theorem color_table (h : Colors M B turns p) (L : Layers B copies one two) (placed : Placing B read copies (one ++ two)) :
    Promises (colorProgram M B turns p read) (fun s => s &&& scope (one ++ two) = s) (Syndromes.allowed (one ++ two) L.possible) := fun s inside w =>
  have := h.good
  have right := L.right h.pairs inside
  have ⟨low, same⟩ := placed s inside
  (color_spec h s ⟨low, same ▸ right.1⟩ w).weaken fun c chosen => right.2 c (by dsimp only at chosen; rwa [same] at chosen)

/-- **Each answer that the promise allows is in the table.** -/
theorem Layers.each [B.Good] (pairs : B.Pairs) (L : Layers B copies one two) (placed : Placing B read copies (one ++ two)) {s : Nat} (inside : s &&& scope (one ++ two) = s) {w c : Nat}
    (chosen : Color.Chosen B (Color.stands (read s) B.detectors) 3 w c) : Syndromes.allowed (one ++ two) L.possible s (some c) :=
  (L.right pairs inside).2 _ ⟨w, c, (placed s inside).2 ▸ chosen, rfl⟩

/-- **The program has an answer, and its promise allows it.** -/
theorem color_chosen (h : Colors M B turns p) (L : Layers B copies one two) (placed : Placing B read copies (one ++ two)) {s : Nat} (inside : s &&& scope (one ++ two) = s) :
    ∃ w c, color M B turns p read s = some c ∧ Color.Chosen B (Color.stands (read s) B.detectors) 3 w c := by
  have := h.good
  obtain ⟨n, turning, enough⟩ := h.turning
  obtain ⟨c, answers, w, chosen⟩ := Color.answered h.planned h.pairs turning enough h.sound h.sized ((placed s inside).2 ▸ (L.right h.pairs inside).1)
  exact ⟨w, c, (Tabled.answers_iff h.sound h.sized).1 answers, chosen⟩

/-- For each syndrome of these detectors the program has an answer, and it is in the table. -/
theorem color_allowed (h : Colors M B turns p) (L : Layers B copies one two) (placed : Placing B read copies (one ++ two)) {s : Nat} (inside : s &&& scope (one ++ two) = s) :
    Syndromes.allowed (one ++ two) L.possible s (color M B turns p read s) := by
  have := h.good
  obtain ⟨w, c, answers, chosen⟩ := color_chosen h L placed inside
  exact answers ▸ L.each h.pairs placed inside chosen

variable {C : Circuit} {X : Experiment} {part : Nat → Nat} {low high : Rat}

/-- **The lower end for the decoder for color codes.** -/
theorem color_lower (h : Colors M B turns p) (L : Layers B copies one two) (placed : Placing B read copies (one ++ two)) (sum : Syndromes.Rated C (one ++ two) L.possible low high) (shows : C.Shows X part)
    (same : ∀ s, select (one ++ two) (part s) = select (one ++ two) s) (inside : ∀ E, X.seen E &&& scope (one ++ two) = X.seen E) : Derives (color M B turns p read) X X.noneOrOther .ge low :=
  Syndromes.rated_lower sum shows same (color_computes h) (color_table h L placed) inside

/-- **The upper end for the decoder for color codes.** -/
theorem color_upper (h : Colors M B turns p) (L : Layers B copies one two) (placed : Placing B read copies (one ++ two)) (sum : Syndromes.Rated C (one ++ two) L.possible low high) (shows : C.Shows X part)
    (same : ∀ s, select (one ++ two) (part s) = select (one ++ two) s) (inside : ∀ E, X.seen E &&& scope (one ++ two) = X.seen E) : Derives (color M B turns p read) X X.noneOrOther .le high :=
  Syndromes.rated_upper sum shows same (color_computes h) (color_table h L placed) inside
end

end LerProof
