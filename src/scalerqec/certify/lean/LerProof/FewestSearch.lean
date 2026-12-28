import LerProof.Fewest
/-!
# A search that finds the chain with the fewest faults

The search counts the slack in units.  It keeps a little memory, enough to pass over most chains of which a part could be
improved.  After a run that ended at `b` it is in one of a few *classes*; a class hides some nodes, and no gap leads to
them.  Before a run from `a` it is in one of a few *groups*, which tell where the gap came from; the group decides which
single faults may follow, and in which class each of them ends.

Runs of more than one fault are taken in pieces of at most `K` faults and carry no memory.  A gap that leads further than a
node sees is cut on a shortest way.
-/
namespace LerProof.Fewest
open DecoderProof
open Net (edges places)
open Hop (next Pass Firm Firms nodes)

/-- The rules of the search. -/
structure Rules where
  /-- `sees h x`: a gap may lead from `h` to `x`. -/
  sees : Nat → Nat → Bool
  /-- A gap from `h` may be cut at `x`. -/
  cut : Nat → Nat → Bool
  /-- Units that a gap from `h` to `x` costs, and that a run from `a` to `c` saves. -/
  gap : Nat → Nat → Nat
  gain : Nat → Nat → Nat
  /-- The least and the largest slack at a node, and the slack with which the chain may end after a run. -/
  low : Nat → Nat
  top : Nat → Nat
  close : Nat → Nat
  /-- The group in which a gap from `h` arrives at `x`. -/
  group : Nat → Nat → Nat
  /-- `hide b j x`: after a run that ended at `b` in class `j`, no gap leads to `x`. -/
  hide : Nat → Nat → Nat → Bool
  /-- `after a g i`: the class after the single fault `i` from `a`, if group `g` allows this fault. -/
  after : Nat → Nat → Nat → Option Nat

/-- Where the search stands: after a run that ended at `h`, in class `j`, or before a run from `a`, in group `g`; with
slack `b`. -/
inductive Stage
  | free (h j b : Nat)
  | go (a g b : Nat)

/-- The walks from `a` with `k` faults that do not come back to `a`, each with the node it leads to. -/
def walks (N : Net) (a : Nat) : Nat → List (List Nat × Nat)
  | 0 => [([], a)]
  | k + 1 => (walks N a k).flatMap (longer N (fun _ => true) a)

namespace Rules
variable (R : Rules) (N : Net) (K : Nat)

/-- The nodes where a gap from `h` can end.  At the start a run may begin at the near side itself. -/
def ends (h : Nat) : List Nat :=
  (if h = N.near then [N.near] else []) ++ (List.range N.n).filter fun x => x != h && R.sees h x

/-- The slack after a run from `a` to `c`. -/
def saved (a c b : Nat) : Nat := min (b + R.gain a c) (R.top c)

/-- The moves after a run, or after a cut. -/
def gaps (h j b : Nat) : List (List Nat × Stage) :=
  ((R.ends N h).filter fun x => !R.hide h j x && decide (R.gap h x + R.low x ≤ b)).flatMap fun x =>
    ([], .go x (R.group h x) (min (b - R.gap h x) (R.top x))) ::
      if R.cut h x then [([], .free x 0 (min (b - R.gap h x) (R.top x)))] else []

/-- One fault. -/
def singles (a g b : Nat) : List (List Nat × Stage) :=
  (N.darts a).flatMap fun d => match R.after a g d.1 with
    | none => []
    | some j => [([d.1], .free d.2 j (R.saved a d.2 b))]

/-- A piece of a longer run: the run ends with it, or it has `K` faults and the run goes on. -/
def pieces (a b : Nat) : List (List Nat × Stage) :=
  ((List.range (K - 1)).flatMap fun k => (walks N a (k + 2)).map fun r => (r.1, .free r.2 0 (R.saved a r.2 b))) ++
    (walks N a K).map fun r => (r.1, .go r.2 0 (R.saved a r.2 b))

def moves : Stage → List (List Nat × Stage)
  | .free h j b => R.gaps N h j b
  | .go a g b => R.singles N a g b ++ R.pieces N K a b

def stop : Stage → Bool
  | .free h _ b => decide (R.close h ≤ b)
  | .go _ _ _ => false

/-- The fault sets that the search finds within `n` moves. -/
def found : Nat → Stage → List (List Nat)
  | 0, s => if R.stop s then [[]] else []
  | n + 1, s => if R.stop s then [[]] else (R.moves N K s).flatMap fun m => (found n m.2).map (m.1 ++ ·)

/-- The rules fit the graph: with `u` in a unit, a slack `s` at node `x` is counted as `s + off x`, rounded up. -/
structure Fit (u κ : Nat) (off : Nat → Nat) : Prop where
  unit : 0 < u
  len : 2 ≤ K
  gap_le : ∀ h x, h ≤ N.near → x ∈ R.ends N h → N.Reach h x → u * R.gap h x + off x ≤ N.dist h x + off h
  low : ∀ x ≤ N.near, off x ≤ u * R.low x + N.height x + κ ∧ u * R.low x + N.height x + κ < off x + u
  top : ∀ x ≤ N.near, N.height x + off x ≤ u * R.top x
  close : ∀ h ≤ N.near, N.Reach h N.far → u * R.close h + κ < N.dist h N.far + off h + u
  gain : ∀ a T c, a ≤ N.near → N.Walk a T c → c ≠ a → T.length ≤ K → N.gain a c + off c ≤ u * R.gain a c + off a
  /-- A shortest way to a node that `h` does not see passes a node where the gap may be cut. -/
  leave : ∀ h x, h ≤ N.near → x < N.n → x ≠ h → N.Reach h x → R.sees h x = false → ∃ m ∈ R.ends N h, R.cut h m = true ∧
    N.Reach h m ∧ N.Reach m x ∧ N.dist h m + N.dist m x ≤ N.dist h x ∧ 0 < N.dist h m
  start : R.group N.near N.near = 0
  open_ : ∀ b x, R.hide b 0 x = false
  /-- A fault that is not allowed shortens the way that has led to it. -/
  drop : ∀ h x i c, h ≤ N.near → x ∈ R.ends N h → N.Uses ⟨i, x, c⟩ → R.after x (R.group h x) i = none →
    N.dist h c + N.gain x c ≤ N.dist h x
  /-- To the nodes that are hidden after a fault, the way is shorter without this fault, or when it is turned round. -/
  keep : ∀ h x i c j, h ≤ N.near → x ∈ R.ends N h → N.Uses ⟨i, x, c⟩ → R.after x (R.group h x) i = some j →
    ∀ v, R.hide c j v = true → N.dist x v + N.gain x c ≤ N.dist c v ∨ x ≠ N.near ∧ c ≠ N.far ∧
      N.dist h c + N.height x ≤ N.dist h x + N.height c ∧ (N.dist x v + N.height c < N.dist c v + N.height x ∨
        N.dist x v + N.height c = N.dist c v + N.height x ∧ N.u i ≠ x)
  /-- Group `0` knows nothing about the way before. -/
  zero : ∀ x i c, N.Uses ⟨i, x, c⟩ → ∃ j, R.after x 0 i = some j ∧
    ∀ v, R.hide c j v = true → N.dist x v + N.gain x c ≤ N.dist c v

end Rules

/-! ## Finding faults -/

variable {R : Rules} {N : Net} {K : Nat}

/-- Within `n` moves from the stage `s` the search finds some of the faults `E`. -/
private def Finds (R : Rules) (N : Net) (K n : Nat) (E : List Nat) (s : Stage) : Prop :=
  ∃ F ∈ R.found N K n s, F.Sublist E

theorem found_mono {j k : Nat} (h : j ≤ k) {s : Stage} {F : List Nat} (hF : F ∈ R.found N K j s) :
    F ∈ R.found N K k s := by
  induction j generalizing k s F with
  | zero =>
    simp only [Rules.found] at hF
    split at hF
    · rename_i hs; cases k <;> simpa [Rules.found, hs] using hF
    · simp at hF
  | succ j ih =>
    obtain ⟨k, rfl⟩ : ∃ i, k = i + 1 := ⟨k - 1, by omega⟩
    simp only [Rules.found] at hF ⊢
    split at hF
    · rename_i hs; simpa [hs] using hF
    · rename_i hs
      rw [if_neg hs]
      simp only [List.mem_flatMap, List.mem_map] at hF ⊢
      obtain ⟨m, hm, G, hG, rfl⟩ := hF
      exact ⟨m, hm, G, ih (by omega) hG, rfl⟩

private theorem Finds.mono {j k : Nat} (h : j ≤ k) {E : List Nat} {s : Stage} (A : Finds R N K j E s) :
    Finds R N K k E s := by
  obtain ⟨F, hF, sub⟩ := A; exact ⟨F, found_mono h hF, sub⟩

private theorem Finds.stop {n : Nat} {E : List Nat} {h j b : Nat} (hb : R.close h ≤ b) :
    Finds R N K n E (.free h j b) := by
  refine ⟨[], ?_, List.nil_sublist _⟩
  cases n <;> simp [Rules.found, Rules.stop, hb]

/-- A move adds the faults that it names. -/
private theorem Finds.step {n : Nat} {P E : List Nat} {s t : Stage} (hm : (P, t) ∈ R.moves N K s)
    (A : Finds R N K n E t) : Finds R N K (n + 1) (P ++ E) s := by
  obtain ⟨F, hF, sub⟩ := A
  by_cases hs : R.stop s = true
  · exact ⟨[], by simp [Rules.found, hs], List.nil_sublist _⟩
  · refine ⟨P ++ F, ?_, sub.append_left _⟩
    simp only [Rules.found, if_neg hs, List.mem_flatMap, List.mem_map]
    exact ⟨_, hm, F, hF, rfl⟩

private theorem mem_walks {a k c : Nat} {Q : List Dart} (hQ : N.Walk a Q c) (len : Q.length = k)
    (ne : ∀ d ∈ Q, d.b ≠ a) : (edges Q, c) ∈ walks N a k := by
  induction k generalizing Q c with
  | zero =>
    obtain rfl := List.length_eq_zero_iff.1 len
    cases hQ; simp [walks]
  | succ k ih =>
    obtain rfl | ⟨S, d, rfl⟩ := List.eq_nil_or_concat Q
    · simp at len
    · rw [List.concat_eq_append] at *
      have split : ∀ {S : List Dart} {a}, N.Walk a (S ++ [d]) c → N.Walk a S d.a ∧ N.Uses d ∧ d.b = c := by
        intro S
        induction S with
        | nil => exact fun h => ⟨h.2.1.symm, h.1, h.2.2⟩
        | cons c S ih => exact fun h => ⟨⟨h.1, h.2.1, (ih h.2.2).1⟩, (ih h.2.2).2⟩
      obtain ⟨hS, hd, rfl⟩ := split hQ
      have := ih hS (by simpa using len) fun c hc => ne c (by simp [hc])
      exact List.mem_flatMap.2 ⟨_, this, mem_longer.2 ⟨d.i, hd, ne d (by simp), rfl, by simp⟩⟩

/-! ## The search follows the chain -/

private theorem le_of_units {u a b : Nat} (h : u * a < u * b + u) : a ≤ b :=
  Nat.le_of_lt_succ (Nat.lt_of_mul_lt_mul_left (a := u) (by rwa [Nat.mul_succ]))

/-- Moves that the search needs for the runs `rs` after a gap from `h`. -/
private noncomputable def fuel (N : Net) : Nat → List Hop → Nat
  | _, [] => 0
  | h, r :: rs => N.dist h r.a + 1 + (r.P.length + fuel N r.b rs)

/-- What the slack `b` in units says about the exact slack `s` at node `h`. -/
private def Slack (R : Rules) (N : Net) (u : Nat) (off : Nat → Nat) (h : Nat) (s : Int) (b : Nat) : Prop :=
  s ≤ N.height h ∧ s + off h ≤ (u * b : Nat) ∧ b ≤ R.top h

/-- The search can go on after a run that ended at `h`. -/
private def Follows (R : Rules) (N : Net) (K u κ : Nat) (off : Nat → Nat) (h : Nat) (rs : List Hop) : Prop :=
  ∀ s j b, Pass N κ h s rs → Slack R N u off h s b →
    (∀ v, R.hide h j v = true → N.dist h (next N rs) < N.dist h v + N.dist v (next N rs)) →
    Finds R N K (fuel N h rs) (rs.flatMap fun r => edges r.P) (.free h j b)

variable {u κ : Nat} {off : Nat → Nat}

/-- The slack after a run. -/
private theorem Slack.run (fit : R.Fit N K u κ off) {a c b : Nat} {s : Int} (hs : Slack R N u off a s b)
    (hc : c ≤ N.near) (hg : N.gain a c + off c ≤ u * R.gain a c + off a) :
    Slack R N u off c (min (s + N.gain a c) (N.height c)) (R.saved a c b) := by
  obtain ⟨-, le, -⟩ := hs
  have top := fit.top c hc
  refine ⟨by omega, ?_, Nat.min_le_right ..⟩
  rw [Rules.saved]
  rcases Nat.le_total (b + R.gain a c) (R.top c) with h | h
  · rw [Nat.min_eq_left h, Nat.mul_add]; omega
  · rw [Nat.min_eq_right h]; omega

/-- A run, or the rest of one, about whose beginning nothing is known. -/
private theorem long (hN : N.Ok) (fit : R.Fit N K u κ off) {rs : List Hop} {c : Nat} (hc : c ≤ N.near)
    (go : Follows R N K u κ off c rs) (n : Nat) : ∀ (a g b : Nat) (s : Int) (P : List Dart), P.length = n → a ≤ N.near →
      N.Walk a P c → P ≠ [] → (P.length = 1 → g = 0) → (places P ++ [c]).Nodup → Slack R N u off a s b →
      Pass N κ c (min (s + N.gain a c) (N.height c)) rs →
      (∀ S d, P = S ++ [d] → N.dist d.b (next N rs) < N.dist d.a (next N rs) + N.gain d.a d.b) →
      Finds R N K (P.length + fuel N c rs) (edges P ++ rs.flatMap fun r => edges r.P) (.go a g b) := by
  have hx : ∀ {s : Int}, Pass N κ c s rs → next N rs ≤ N.near := fun p => by
    obtain ⟨T, hT⟩ := p.reach; exact hT.end_le hN hc
  induction n using Nat.strongRecOn with
  | ind n ih =>
    intro a g b s P len ha hP ne one nodup hs p drop
    have away : ∀ {P : List Dart} {a}, N.Walk a P c → (places P ++ [c]).Nodup → P ≠ [] → ∀ d ∈ P, d.b ≠ a := by
      intro P a hP nodup ne d hd e
      -- The node `d.b` is left by the next fault, or it is the end.
      have mem : ∀ {P : List Dart} {a}, N.Walk a P c → ∀ d ∈ P, d.b ∈ (places P ++ [c]).tail := by
        intro P
        induction P with
        | nil => simp
        | cons d P ih =>
          intro a h
          refine List.forall_mem_cons.2 ⟨?_, fun d' hd' => ?_⟩
          · cases P with
            | nil => have e : d.b = c := h.2.2; simp [e]
            | cons d' P => simp [h.2.2.2.1]
          · exact List.mem_of_mem_tail (ih h.2.2 d' hd')
      cases P with
      | nil => exact ne rfl
      | cons d' P =>
        have := mem hP d hd
        rw [e, ← hP.2.1] at this
        exact (List.nodup_cons.1 nodup).1 this
    have away' := away hP nodup ne
    by_cases h₁ : P.length = 1
    · -- One fault.
      obtain ⟨d, rfl⟩ := List.length_eq_one_iff.1 h₁
      obtain ⟨hd, rfl, rfl⟩ := hP
      obtain ⟨j, hj, hide⟩ := fit.zero d.a d.i d.b hd
      have hs' := hs.run fit hc (fit.gain d.a [d] d.b ha ⟨hd, rfl, rfl⟩ (away' d (by simp)) (by simpa using Nat.le_of_succ_le fit.len))
      have hm : ([d.i], Stage.free d.b j (R.saved d.a d.b b)) ∈ R.moves N K (.go d.a g b) := by
        rw [one rfl]
        refine List.mem_append_left _ (List.mem_flatMap.2 ⟨(d.i, d.b), Net.mem_darts.2 hd, ?_⟩)
        simp only [hj]; simp
      refine (Finds.step hm (go _ j _ p hs' fun v hv => ?_)).mono (by simp; omega)
      have := hide v hv
      have := drop [] d rfl
      have := N.dist_tri (c := next N rs) v ha (hx p)
      omega
    by_cases h₂ : P.length ≤ K
    · -- The run ends with this piece.
      have pos := List.length_pos_iff.2 ne
      have mem := mem_walks hP rfl away'
      have hca : c ≠ a := by
        obtain rfl | ⟨S, d, rfl⟩ := List.eq_nil_or_concat P
        · exact absurd rfl ne
        · have last : ∀ {S : List Dart} {a}, N.Walk a (S ++ [d]) c → d.b = c := by
            intro S
            induction S with
            | nil => exact fun h => h.2.2
            | cons c S ih => exact fun h => ih h.2.2
          rw [List.concat_eq_append] at *
          exact last hP ▸ away' d (by simp)
      have hs' := hs.run fit hc (fit.gain a P c ha hP hca h₂)
      have hm : (edges P, Stage.free c 0 (R.saved a c b)) ∈ R.moves N K (.go a g b) := by
        refine List.mem_append_right _ (List.mem_append_left _ (List.mem_flatMap.2 ⟨P.length - 2, List.mem_range.2 (by omega), ?_⟩))
        rw [Nat.sub_add_cancel (by omega)]
        exact List.mem_map.2 ⟨_, mem, rfl⟩
      exact (Finds.step hm (go _ 0 _ p hs' fun v hv => by rw [fit.open_] at hv; cases hv)).mono (by omega)
    · -- A piece of `K` faults, and the run goes on.
      have hK := fit.len
      have part : ∀ {S T : List Dart} {a}, N.Walk a (S ++ T) c → ∃ w, N.Walk a S w ∧ N.Walk w T c := by
        intro S T
        induction S with
        | nil => exact fun h => ⟨_, rfl, h⟩
        | cons d S ih => intro a h; obtain ⟨w, h₁, h₂⟩ := ih h.2.2; exact ⟨w, ⟨h.1, h.2.1, h₁⟩, h₂⟩
      obtain ⟨Q, T, rfl, hQ⟩ : ∃ Q T, P = Q ++ T ∧ Q.length = K :=
        ⟨P.take K, P.drop K, (List.take_append_drop ..).symm, by rw [List.length_take]; omega⟩
      obtain ⟨w, hwQ, hwT⟩ := part hP
      have hw := hwQ.end_le hN ha
      rw [List.length_append] at h₂ len
      have hT : T ≠ [] := by rintro rfl; simp at h₂; omega
      have hwa : w ≠ a := by
        cases T with
        | nil => exact absurd rfl hT
        | cons d T =>
          rw [← hwT.2.1]
          cases Q with
          | nil => simp at hQ; omega
          | cons d' Q =>
            intro e
            have := List.nodup_cons.1 nodup
            exact this.1 (by simp [e, hP.2.1])
      have mem := mem_walks hwQ hQ fun d hd => away' d (by simp [hd])
      have hs' := hs.run fit hw (fit.gain a Q w ha hwQ hwa (by omega))
      have hm : (edges Q, Stage.go w 0 (R.saved a w b)) ∈ R.moves N K (.go a g b) :=
        List.mem_append_right _ (List.mem_append_right _ (List.mem_map.2 ⟨_, mem, rfl⟩))
      have tri := Net.gain_tri ha hw hc
      have up := (Net.height_le_gain hw hc).2
      have rest := ih T.length (by omega) w 0 (R.saved a w b) _ T rfl hw hwT hT (fun _ => rfl)
        (nodup.sublist (by simp)) hs' (p.weaken p.reach (by omega)) fun S d e => drop (Q ++ S) d (by rw [e, List.append_assoc])
      have := (Finds.step hm rest).mono (k := (Q ++ T).length + fuel N c rs) (by rw [List.length_append]; omega)
      simpa using this

/-- A run after a gap from `h` that the search has just closed. -/
private theorem fresh (hN : N.Ok) (fit : R.Fit N K u κ off) {rs : List Hop} {r : Hop} {h b : Nat} {s : Int}
    (hh : h ≤ N.near) (hx : r.a ∈ R.ends N h) (ha : r.a ≤ N.near) (hP : N.Walk r.a r.P r.b) (ne : r.P ≠ [])
    (nodup : (nodes r).Nodup) (go : Follows R N K u κ off r.b rs) (hs : Slack R N u off r.a s b)
    (p : Pass N κ r.b (min (s + N.gain r.a r.b) (N.height r.b)) rs) (firm : Firm N h r (next N rs)) :
    Finds R N K (r.P.length + fuel N r.b rs) (edges r.P ++ rs.flatMap fun r => edges r.P)
      (.go r.a (R.group h r.a) b) := by
  have hb := hP.end_le hN ha
  have hy : next N rs ≤ N.near := by obtain ⟨T, hT⟩ := p.reach; exact hT.end_le hN hb
  by_cases one : r.P.length = 1
  · obtain ⟨a, c, P⟩ := r
    obtain ⟨d, rfl⟩ := List.length_eq_one_iff.1 one
    simp only at *
    obtain ⟨hd, rfl, rfl⟩ := hP
    have hca : d.b ≠ d.a := by
      intro e; simp [nodes, e] at nodup
    have hs' := hs.run fit hb (fit.gain d.a [d] d.b ha ⟨hd, rfl, rfl⟩ hca (by simpa using Nat.le_of_succ_le fit.len))
    have leave := firm.leave
    have drop := firm.drop [] d rfl
    simp only at leave
    cases hj : R.after d.a (R.group h d.a) d.i with
    | none =>
      have := fit.drop h d.a d.i d.b hh hx hd hj
      have := N.dist_tri (c := next N rs) d.b hh hy
      omega
    | some j =>
      have hm : ([d.i], Stage.free d.b j (R.saved d.a d.b b)) ∈ R.moves N K (.go d.a (R.group h d.a) b) := by
        refine List.mem_append_left _ (List.mem_flatMap.2 ⟨(d.i, d.b), Net.mem_darts.2 hd, ?_⟩)
        simp only [hj]; simp
      refine (Finds.step hm (go _ j _ p hs' fun v hv => ?_)).mono (by simp; omega)
      have tri := N.dist_tri (c := next N rs) v ha hy
      rcases fit.keep h d.a d.i d.b j hh hx hd hj v hv with le | ⟨near, far, le, turn⟩
      · omega
      · have := firm.turn d rfl near far le
        omega
  · exact long hN fit hb go _ _ _ _ _ _ rfl ha hP ne (fun e => absurd e one) nodup hs p firm.drop

private theorem follow (hN : N.Ok) (fit : R.Fit N K u κ off) {rs : List Hop}
    (hrs : ∀ r ∈ rs, N.Walk r.a r.P r.b ∧ r.P ≠ []) (nodup : (rs.flatMap nodes).Nodup) :
    ∀ h, h ≤ N.near → (rs = [] ∨ h = N.near ∨ next N rs ≠ h) → Firms N h rs → Follows R N K u κ off h rs := by
  induction rs with
  | nil =>
    intro h hh _ _ s j b p hs _
    have := fit.close h hh p.1
    have low := p.2
    rw [Net.height_far] at low
    exact .stop (le_of_units (u := u) (by have := hs.2.1; omega))
  | cons r rs ih =>
    obtain ⟨⟨hP, ne⟩, hrs⟩ := List.forall_mem_cons.1 hrs
    rw [List.flatMap_cons] at nodup
    obtain ⟨nodup, nodup', apart⟩ := List.nodup_append.1 nodup
    have start : ∃ d T, r.P = d :: T ∧ N.Uses d ∧ d.a = r.a := by
      cases hc : r.P with
      | nil => exact absurd hc ne
      | cons d T => rw [hc] at hP; exact ⟨d, T, rfl, hP.1, hP.2.1⟩
    have ha : r.a ≤ N.near := by obtain ⟨d, T, -, hd, e⟩ := start; exact e ▸ hd.le hN
    have hf : r.a ≠ N.far := by obtain ⟨d, T, -, hd, e⟩ := start; exact e ▸ hd.2.2.1
    have hb := hP.end_le hN ha
    have go (h : Nat) (firms : Firms N h (r :: rs)) : Follows R N K u κ off r.b rs := by
      refine ih hrs nodup' r.b hb ?_ firms.2
      cases rs with
      | nil => exact .inl rfl
      | cons r' rs =>
        refine .inr (.inr fun e => ?_)
        have : r'.a ∈ (r' :: rs).flatMap nodes := by
          obtain ⟨d, T, hc, hd, e⟩ : ∃ d T, r'.P = d :: T ∧ N.Uses d ∧ d.a = r'.a := by
            obtain ⟨hP, ne⟩ := hrs r' (by simp)
            cases hc : r'.P with
            | nil => exact absurd hc ne
            | cons d T => rw [hc] at hP; exact ⟨d, T, rfl, hP.1, hP.2.1⟩
          simp [nodes, hc, e]
        exact apart r.b (by simp [nodes]) r'.a this e.symm
    -- By induction on the length of the gap.
    suffices all : ∀ D h, N.dist h r.a ≤ D → h ≤ N.near → (h = N.near ∨ r.a ≠ h) → Firms N h (r :: rs) →
        ∀ s j b, Pass N κ h s (r :: rs) → Slack R N u off h s b →
        (∀ v, R.hide h j v = true → N.dist h r.a < N.dist h v + N.dist v r.a) →
        Finds R N K (D + 1 + (r.P.length + fuel N r.b rs)) ((r :: rs).flatMap fun r => edges r.P) (.free h j b) from
      fun h hh hn firms s j b p hs hide => all _ h (Nat.le_refl _) hh (hn.resolve_left (by simp)) firms s j b p hs hide
    intro D
    induction D using Nat.strongRecOn with
    | ind D gap =>
      intro h hD hh hn firms s j b p hs hide
      obtain ⟨reach, low, p'⟩ := p
      obtain ⟨le_height, le, -⟩ := hs
      -- The move from `h` to a node `x` on the way.
      have move {x : Nat} (hx : x ∈ R.ends N h) (hx' : x ≤ N.near) (hr : N.Reach h x)
          (way : N.dist h x + N.dist x r.a ≤ N.dist h r.a) : R.hide h j x = false ∧ R.gap h x + R.low x ≤ b ∧
          Slack R N u off x (s - N.dist h x) (min (b - R.gap h x) (R.top x)) := by
        have g := fit.gap_le h x hh hx hr
        have l := (fit.low x hx').2
        have t := fit.top x hx'
        have h₁ := Net.height_le hh hx'
        have h₂ := Net.height_le' hx' ha
        have le' : R.gap h x + R.low x ≤ b := le_of_units (u := u) (by rw [Nat.mul_add]; omega)
        refine ⟨?_, le', by omega, ?_, Nat.min_le_right ..⟩
        · cases hv : R.hide h j x with
          | false => rfl
          | true => have := hide x hv; omega
        · rcases Nat.le_total (b - R.gap h x) (R.top x) with c | c
          · rw [Nat.min_eq_left c, Nat.mul_sub]
            have := Nat.mul_le_mul_left u (show R.gap h x ≤ b by omega); omega
          · rw [Nat.min_eq_right c]; omega
      by_cases hx : r.a ∈ R.ends N h
      · obtain ⟨h₁, h₂, hs'⟩ := move hx ha reach (by rw [Net.dist_self]; omega)
        have hm : ([], Stage.go r.a (R.group h r.a) (min (b - R.gap h r.a) (R.top r.a))) ∈ R.moves N K (.free h j b) :=
          List.mem_flatMap.2 ⟨r.a, List.mem_filter.2 ⟨hx, by simp [h₁, h₂]⟩, List.mem_cons_self⟩
        have := fresh hN fit hh hx ha hP ne nodup (go h firms) hs' p' firms.1
        exact (Finds.step hm this).mono (by omega)
      · -- The node is not seen from here.
        have hxn : r.a ≠ N.near := fun e => hx (by
          have : h = N.near := by obtain ⟨T, hT⟩ := reach; exact Net.Reach.to_near ⟨T, e ▸ hT⟩
          simp [Rules.ends, this, e])
        have hxh : r.a ≠ h := hn.elim (fun e => e ▸ hxn) id
        have hx' : r.a < N.n := by
          have h₁ : r.a ≤ N.n + 1 := ha
          have h₂ : r.a ≠ N.n := hf
          have h₃ : r.a ≠ N.n + 1 := hxn
          omega
        have unseen : R.sees h r.a = false := by
          cases hv : R.sees h r.a with
          | false => rfl
          | true => exact absurd (List.mem_append_right _ (List.mem_filter.2 ⟨List.mem_range.2 hx', by simp [hv, hxh]⟩)) hx
        obtain ⟨m, hm, cut, r₁, r₂, way, pos⟩ := fit.leave h r.a hh hx' hxh reach unseen
        have hm' : m ≤ N.near := by obtain ⟨T, hT⟩ := r₁; exact hT.end_le hN hh
        obtain ⟨h₁, h₂, hs'⟩ := move hm hm' r₁ way
        have hmv : ([], Stage.free m 0 (min (b - R.gap h m) (R.top m))) ∈ R.moves N K (.free h j b) :=
          List.mem_flatMap.2 ⟨m, List.mem_filter.2 ⟨hm, by simp [h₁, h₂]⟩, by simp [cut]⟩
        have hy : next N rs ≤ N.near := by obtain ⟨T, hT⟩ := p'.reach; exact hT.end_le hN hb
        have firm : Firm N m r (next N rs) := by
          obtain ⟨leave, drop, turn⟩ := firms.1
          have t₁ := N.dist_tri (c := next N rs) m hh hy
          have t₂ := N.dist_tri (c := r.b) m hh hb
          have t₃ := N.dist_tri (c := r.a) m hh ha
          refine ⟨by omega, drop, fun d hd near far le => turn d hd near far ?_⟩
          have : d.a = r.a ∧ d.b = r.b := by rw [hd] at hP; exact hP.2
          rw [this.1, this.2] at le ⊢; omega
        have := gap (N.dist m r.a) (by omega) m (Nat.le_refl _) hm' (.inr fun e => hx (e ▸ hm)) ⟨firm, firms.2⟩
          (s - N.dist h m) 0 _ ((Pass.weaken (rs := r :: rs) ⟨reach, low, p'⟩ r₂ (by simp only [next]; omega))) hs'
          fun v hv => by rw [fit.open_] at hv; cases hv
        exact (Finds.step hmv this).mono (by omega)

/-- Different numbers below `m` are at most `m` many. -/
private theorem length_le {l : List Nat} {m : Nat} (nodup : l.Nodup) (lt : ∀ i ∈ l, i < m) : l.length ≤ m := by
  induction m generalizing l with
  | zero => cases l with
    | nil => exact Nat.le_refl _
    | cons i l => exact absurd (lt i (by simp)) (Nat.not_lt_zero _)
  | succ m ih =>
    have := ih (l := l.erase m) (nodup.erase m) fun i hi => by
      have h₁ := lt i (List.mem_of_mem_erase hi)
      have h₂ : i ≠ m := fun e => by subst e; exact nodup.not_mem_erase hi
      omega
    rw [List.length_erase] at this
    split at this <;> omega

private theorem fuel_le {M : Nat} (hM : ∀ a ≤ N.near, ∀ b ≤ N.near, N.dist a b ≤ M) (hN : N.Ok) {rs : List Hop}
    (hrs : ∀ r ∈ rs, N.Walk r.a r.P r.b ∧ r.P ≠ []) :
    ∀ h ≤ N.near, fuel N h rs ≤ (M + 2) * (rs.flatMap fun r => edges r.P).length := by
  induction rs with
  | nil => exact fun _ _ => Nat.zero_le _
  | cons r rs ih =>
    intro h hh
    obtain ⟨⟨hP, ne⟩, hrs⟩ := List.forall_mem_cons.1 hrs
    have ha : r.a ≤ N.near := by
      cases hc : r.P with
      | nil => exact absurd hc ne
      | cons d T => rw [hc] at hP; exact hP.2.1 ▸ hP.1.le hN
    have := hM h hh r.a ha
    have := ih hrs r.b (hP.end_le hN ha)
    have pos := List.length_pos_iff.2 ne
    rw [List.flatMap_cons, List.length_append, List.length_map, Nat.mul_add, fuel]
    have := Nat.mul_le_mul_left (M + 1) pos
    have : (M + 2) * r.P.length = (M + 1) * r.P.length + r.P.length := by rw [Nat.add_mul (M + 1) 1, Nat.one_mul]
    omega

/-- **Coverage.**  On every bad pattern the search finds different faults that all occurred.  The number of moves does not
depend on the pattern. -/
theorem cover (hN : N.Ok) (hJ : N.Joined) (fit : R.Fit N K u κ off) {b : Nat} (hb : off N.near ≤ u * b)
    (hb' : b ≤ R.top N.near) : ∃ n, ∀ e, N.Bad κ e →
      ∃ F ∈ R.found N K n (.free N.near 0 b), F.Nodup ∧ ∀ i ∈ F, i < N.m ∧ e i = true := by
  obtain ⟨M, hM⟩ := N.dist_bounded
  refine ⟨(M + 2) * N.m, fun e he => ?_⟩
  obtain ⟨rs, track, pass, firms⟩ := Hop.exists_firm hN hJ he
  have hrs : ∀ r ∈ rs, N.Walk r.a r.P r.b ∧ r.P ≠ [] := fun r hr => ⟨(track.walk r hr).1, (track.walk r hr).2.1⟩
  have faults : ∀ i ∈ rs.flatMap fun r => edges r.P, i < N.m ∧ e i = true := fun i hi => by
    obtain ⟨r, hr, hi⟩ := List.mem_flatMap.1 hi
    exact ⟨(track.walk r hr).1.lt i hi, (track.walk r hr).2.2 i hi⟩
  obtain ⟨F, hF, sub⟩ := follow hN fit hrs track.apart N.near (Nat.le_refl _) (.inr (.inl rfl)) firms 0 0 b pass
    ⟨by simp, by omega, hb'⟩ fun v hv => by rw [fit.open_] at hv; cases hv
  exact ⟨F, found_mono (Nat.le_trans (fuel_le hM hN hrs _ (Nat.le_refl _)) (Nat.mul_le_mul_left _
    (length_le track.once fun i hi => (faults i hi).1))) hF, track.once.sublist sub, fun i hi => faults i (sub.subset hi)⟩

end LerProof.Fewest
