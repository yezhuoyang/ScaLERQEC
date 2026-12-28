import LerProof.SoundState
/-!
# Soundness of the search

If the result of the program in `Forest` is below `M.bad`, then it is the value of everything that a search finds from the
given state on (`Finds`).  `Explored` has rules by which a search is put together, and each step of the program follows one:

* **An edge is tried** (`use_right`).  A cycle contains this edge or not (`Explored.split`).  The program computes both
  states: the one after the edge was used, and the one where it is only locked.
* **A cycle was found**, if no detector is violated (`Explored.closed`).
* **The search stops**, if the free edges cannot repair the violated detectors within the size `W` (`Explored.stop`).  This
  follows from `coverage`: `dead_right` says what the test of the program shows, and `lighter_right` counts the heavy edges.
* **The end of a list.**  Each cycle contains a free edge at the violated detector (`exists_free`).  So no cycle is left if
  there is no such edge (`Explored.none`).  If there are some, one test rejects all of them (`Explored.rejected`), see
  `reject_right`.  The same test shows that the search gets stuck at a detector (`stuck_right`).
* **Two edges at once** (`close_right`).  The second one completes a cycle, and without it the search stops.

So there is one induction over the plan (`eval_right`).  All values are sums of natural numbers.  So if the program gives up
somewhere, with the value `M.bad`, then the result is not below `M.bad`.
-/
namespace LerProof
open DecoderProof
open Graph
namespace Forest
open Layout

/-- The bare recursor for `a = b`, as an ordinary `if`. -/
private theorem if_beq (a b x y : Nat) : (if! (Nat.beq a b) then x else y) = if a = b then x else y := by
  cases h : Nat.beq a b
  · rw [if_neg (Nat.ne_of_beq_eq_false h)]
  · rw [if_pos (Nat.eq_of_beq_eq_true h)]

variable {X : Layout} {G : Graph} {M : Masks} {most : Nat} {D K : Type} {site : D → Site} {known : K → Known}
  (room : X.Room G)

/-! ## The test for a stop -/

include room in
/-- **What the test shows**, if `y j` was added to the field of each edge `j`. -/
private theorem dead_right (masks : X.Masked G M) {T : Nat} {s : State} (h : X.Stores G T s) (len : s.used.length ≤ X.W)
    {y : Nat → Nat} (hy : ∀ j, y j ≤ 7) {t yes least : Nat}
    (small : dead M t yes least (T + tot G.length fun j => y j * 2 ^ X.place j) < M.bad) :
    dead M t yes least (T + tot G.length fun j => y j * 2 ^ X.place j) = yes ∧
      least < ones X.m (G.syndrome (picked s.used)) ∧
      ∀ j < G.length, s.free j = true → X.hits G (G.syndrome (picked s.used)) j + y j ≤ t := by
  have eq : dead M t yes least (T + tot G.length fun j => y j * 2 ^ X.place j)
      = if (T + (tot G.length fun j => y j * 2 ^ X.place j) + ((7 - t) * M.ones + (32767 - least))) &&& M.test = 2 ^ 15
        then yes else M.bad := if_beq ..
  rw [eq] at small ⊢
  split at small
  · next e =>
    refine ⟨if_pos e, ?_⟩
    have sum : T + (tot G.length fun j => y j * 2 ^ X.place j) + ((7 - t) * M.ones + (32767 - least))
        = T + (32767 - least) + tot G.length fun j => (y j + (7 - t)) * 2 ^ X.place j := by
      rw [masks.ones, ← tot_scale, tot_congr (g := fun j => y j * 2 ^ X.place j + (7 - t) * 2 ^ X.place j)
        fun j _ => Nat.add_mul .., tot_plus]; omega
    rw [sum] at e
    have limit (j : Nat) : y j + (7 - t) ≤ 16 := by have := hy j; omega
    obtain ⟨count, fields⟩ := (h.reads room len (a := 32767 - least) (by omega) limit).test room limit masks e
    have := (syndrome_small room h.nodup).2
    have := room.size
    refine ⟨by omega, fun j hj free => ?_⟩
    have := fields j hj
    have := hits_le room (G.syndrome (picked s.used)) j
    simp only [field, free, Bool.toNat_true] at *; omega
  · exact absurd small (Nat.lt_irrefl _)

/-- The free edges have so many violated detectors beyond `t`, taken together. -/
private def excess (X : Layout) (G : Graph) (t : Nat) (s : State) : Nat :=
  tot G.length fun j => if s.free j then X.hits G (G.syndrome (picked s.used)) j - t else 0

include room in
/-- **When the search may stop.**  If there are more violated detectors, then `r` free edges cannot repair all of them. -/
private theorem too_many {T : Nat} {s : State} (h : X.Stores G T s) {r t : Nat} (len : s.used.length + r = X.W)
    (many : t * r + excess X G t s < ones X.m (G.syndrome (picked s.used))) {z : Choice} (hz : G.Cycle z)
    (allowed : s.Allows z) : X.W < G.size z :=
  Nat.lt_of_not_le fun small =>
    Nat.not_le.2 many (coverage room.dets h.nodup h.used hz allowed (r := r) (by omega) t)

section
variable (sites : ∀ d, X.Good G most (site d))
include room sites

/-- **Heavy edges.**  The test takes them out one after the other, and counts what they have beyond `t`. -/
private theorem lighter_right (masks : X.Masked G M) {t yes : Nat} {heavy : List D} {T least : Nat} {s : State}
    (h : X.Stores G T s) (len : s.used.length ≤ X.W)
    (small : lighter M site t (dead M t yes) heavy least T < M.bad) :
    lighter M site t (dead M t yes) heavy least T = yes ∧
      least + excess X G t s < ones X.m (G.syndrome (picked s.used)) := by
  induction heavy generalizing T s least with
  | nil =>
    have := dead_right (yes := yes) (t := t) (least := least) room masks h len (y := fun _ => 0) fun _ => Nat.zero_le _
    simp only [Nat.zero_mul, tot_zero, Nat.add_zero] at this
    obtain ⟨value, few, none⟩ := this small
    refine ⟨value, ?_⟩
    have : excess X G t s = 0 := (tot_congr fun j hj => by
      split
      · exact Nat.sub_eq_zero_of_le (none j hj ‹_›)
      · rfl).trans (tot_zero _)
    omega
  | cons f heavy ih =>
    have eq : lighter M site t (dead M t yes) (f :: heavy) least T = Site.rec (motive := fun _ => Nat) (fun _ _ _ _ => M.bad)
      (fun _ place _ flag _ => if! (Nat.beq (Nat.land T flag) 0) then M.bad
        else lighter M site t (dead M t yes) heavy (Nat.add least (Nat.sub (Nat.land (Nat.shiftRight T place) 7) t))
          (Nat.sub T flag)) (site f) := rfl
    rw [eq] at small ⊢
    have good := sites f
    generalize site f = S at good small ⊢
    cases good with
    | detector => exact absurd small (Nat.lt_irrefl _)
    | edge j hj =>
      dsimp only at small ⊢
      rw [if_beq] at small ⊢
      have read := h.read room len
      cases free : s.free j with
      | false =>
        have locked : Nat.land T (X.flag j) = 0 := (read.locked room hj).2 free
        rw [if_pos locked] at small; exact absurd small (Nat.lt_irrefl _)
      | true =>
        have open' : ¬ Nat.land T (X.flag j) = 0 := fun e => by rw [(read.locked room hj).1 e] at free; cases free
        rw [if_neg open'] at small ⊢
        obtain ⟨value, many⟩ := ih (h.lock free) len small
        refine ⟨value, ?_⟩
        have hits : Nat.land (Nat.shiftRight T (X.place j)) 7 = X.hits G (G.syndrome (picked s.used)) j := read.hits room hj
        have := tot_change hj (f := fun i => if s.free i then X.hits G (G.syndrome (picked s.used)) i - t else 0)
          (g := fun i => if without s.free j i then X.hits G (G.syndrome (picked s.used)) i - t else 0) (by grind)
          (if_pos free) (if_neg (by simp))
        have add (a b : Nat) : Nat.add a b = a + b := rfl
        have sub (a b : Nat) : Nat.sub a b = a - b := rfl
        rw [hits, add, sub] at many
        simp only [excess] at many ⊢; omega

/-! ## Using an edge -/

/-- Twice the units of the detectors whose bits are set in `seen`. -/
private def debts (X : Layout) (G : Graph) (seen : Nat) : Nat :=
  tot X.m fun v => if seen.testBit (64 + v) then 2 * X.unit G v else 0

/-- **Violated detectors are repaired.**  If the bit of `c` is set in `seen`, then `C` has to be corrected for all detectors
in `seen` besides `c`, and the result is `N`.  The program does this. -/
private theorem repair_right {j c : Nat} (hc : c < X.m) {next : Nat → Nat} {others : List D} {seen C : Nat}
    (small : repair M site (X.flag j) (2 ^ (64 + c)) next others seen C < M.bad) :
    seen.testBit (X.place j + 3) = true ∧ seen.testBit (64 + c) = true ∧
      ∀ N, C + 2 * X.unit G c = N + debts X G seen →
        repair M site (X.flag j) (2 ^ (64 + c)) next others seen C = next N := by
  induction others generalizing seen C with
  | nil =>
    have eq : repair M site (X.flag j) (2 ^ (64 + c)) next [] seen C
      = if seen = X.flag j + 2 ^ (64 + c) then next C else M.bad := if_beq ..
    rw [eq] at small ⊢
    split at small
    · next e =>
      rw [if_pos e]
      obtain ⟨bits, flag⟩ := mask_bits room (Nat.pow_lt_pow_right (by decide) hc : 2 ^ c < 2 ^ X.m) j
      rw [← Nat.pow_add, Nat.add_comm, ← e] at bits flag
      refine ⟨flag, by rw [bits c hc]; simp, fun N hN => ?_⟩
      have : debts X G seen = 2 * X.unit G c := by
        rw [debts, ← tot_single hc fun v => 2 * X.unit G v]
        exact tot_congr fun v hv => by rw [bits v hv, Nat.testBit_two_pow]; simp [eq_comm]
      rw [show C = N by omega]
    · exact absurd small (Nat.lt_irrefl _)
  | cons d others ih =>
    have eq : repair M site (X.flag j) (2 ^ (64 + c)) next (d :: others) seen C = Site.rec (motive := fun _ => Nat)
      (fun bit twice _ _ => if! (Nat.beq (Nat.land seen bit) 0) then M.bad
        else repair M site (X.flag j) (2 ^ (64 + c)) next others (Nat.sub seen bit) (Nat.sub C twice))
      (fun _ _ _ _ _ => M.bad) (site d) := rfl
    rw [eq] at small ⊢
    have good := sites d
    generalize site d = S at good small ⊢
    cases good with
    | edge => exact absurd small (Nat.lt_irrefl _)
    | detector v hv =>
      dsimp only at small ⊢
      rw [if_beq] at small ⊢
      have land : Nat.land seen (2 ^ (64 + v)) = (seen.testBit (64 + v)).toNat * 2 ^ (64 + v) := and_two_pow ..
      have pos := Nat.two_pow_pos (64 + v)
      cases bit : seen.testBit (64 + v) with
      | false => rw [land, bit, if_pos (by simp)] at small; exact absurd small (Nat.lt_irrefl _)
      | true =>
        rw [land, bit, if_neg (by simp)] at small ⊢
        obtain ⟨left, e, clear⟩ : ∃ left, Nat.sub seen (2 ^ (64 + v)) = left ∧
            ∀ q, left.testBit q = (seen.testBit q && decide (q ≠ 64 + v)) :=
          ⟨_, rfl, fun q => by
            rw [show Nat.sub seen (2 ^ (64 + v)) = seen ^^^ 2 ^ (64 + v) from sub_two_pow bit, Nat.testBit_xor,
              Nat.testBit_two_pow]
            by_cases e : q = 64 + v
            · subst e; simp [bit]
            · simp [e, Ne.symm e]⟩
        rw [e] at small ⊢
        obtain ⟨flag, last, value⟩ := ih small
        rw [clear, Bool.and_eq_true, decide_eq_true_eq] at flag last
        refine ⟨flag.1, last.1, fun N hN => value N ?_⟩
        have one : debts X G left + 2 * X.unit G v = debts X G seen + 0 :=
          tot_change hv (fun i hi => by rw [clear]; simp [hi]) (by simp [bit]) (by simp [clear])
        have two : 2 * X.unit G c ≤ debts X G left := by
          rw [debts, ← tot_single hc fun v => 2 * X.unit G v]
          exact tot_mono fun i _ => by
            split
            · next e => subst e; rw [clear, last.1, decide_eq_true last.2]; exact Nat.le_refl _
            · exact Nat.zero_le _
        have sub : Nat.sub C (2 * X.unit G v) = C - 2 * X.unit G v := rfl
        rw [sub]; omega

/-- **An edge is tried.**  The program computes the state where it is locked, and the state after it was used. -/
private theorem use_right {T c : Nat} {s : State} (h : X.Stores G T s) (len : s.used.length ≤ X.W) (hc : c < X.m) {e : D}
    {others : List D} {next : Nat → Nat → Nat}
    (small : use M site (2 ^ (64 + c)) (2 * X.unit G c) e others T next < M.bad) :
    ∃ j C, s.free j = true ∧ X.Stores G (T - X.flag j) (skip s j) ∧ X.Stores G C (take s j) ∧
      use M site (2 ^ (64 + c)) (2 * X.unit G c) e others T next = next (T - X.flag j) C := by
  have eq : use M site (2 ^ (64 + c)) (2 * X.unit G c) e others T next = Site.rec (motive := fun _ => Nat)
    (fun _ _ _ _ => M.bad) (fun mask _ _ flag add => repair M site flag (2 ^ (64 + c)) (next (Nat.sub T flag)) others
      (T &&& mask) (T - flag + add - 2 * X.unit G c)) (site e) := rfl
  rw [eq] at small ⊢
  have good := sites e
  generalize site e = S at good small ⊢
  cases good with
  | detector => exact absurd small (Nat.lt_irrefl _)
  | edge j hj =>
    dsimp only at small ⊢
    obtain ⟨flag, last, value⟩ := repair_right room sites hc small
    have read := h.read room len
    obtain ⟨bits, _⟩ := mask_bits room (room.dets j) j
    have free : s.free j = true := by
      rw [← read.free_bit room hj]
      rw [Nat.testBit_and, Bool.and_eq_true] at flag
      exact flag.1
    refine ⟨j, X.code G (take s j), free, h.lock free, h.of_code free, value _ ?_⟩
    have debt : debts X G (T &&& (2 ^ 64 * G.detsAt j + X.flag j))
        = 2 * X.units G (G.syndrome (picked s.used) &&& G.detsAt j) := by
      rw [debts, Layout.units, ← tot_scale]
      exact tot_congr fun v hv => by
        rw [Nat.testBit_and, read.detector v hv, bits v hv, Nat.testBit_and]; split <;> rfl
    have one : 2 * X.unit G c ≤ debts X G (T &&& (2 ^ 64 * G.detsAt j + X.flag j)) := by
      rw [debts, ← tot_single hc fun v => 2 * X.unit G v]
      exact tot_mono fun i _ => by
        split
        · next e => subst e; rw [last]; exact Nat.le_refl _
        · exact Nat.zero_le _
    have := h.taken free
    omega

end

/-! ## What is found -/

variable {cycle other stop : Nat → Nat}

local notation "Found" => Finds X G cycle other stop

/-- The values of two searches are added. -/
private theorem worth_append (f₁ f₂ : List (List Nat)) (t₁ t₂ : List State) :
    worth G cycle other stop (f₁ ++ f₂) (t₁ ++ t₂) = worth G cycle other stop f₁ t₁ + worth G cycle other stop f₂ t₂ := by
  simp only [worth, List.map_append, List.sum_append]; omega

/-- What is found with the edge `j`, and what is found without it. -/
private theorem Finds.split {s : State} {j v₁ v₂ n₁ n₂ : Nat} (h₁ : Found (take s j) v₁ n₁) (h₂ : Found (skip s j) v₂ n₂) :
    Found s (v₁ + v₂) (n₁ + n₂) := by
  obtain ⟨f₁, t₁, e₁, w₁, l₁⟩ := h₁
  obtain ⟨f₂, t₂, e₂, w₂, l₂⟩ := h₂
  exact ⟨f₁ ++ f₂, t₁ ++ t₂, e₁.split e₂, by rw [worth_append, w₁, w₂], by simp only [List.length_append]; omega⟩

/-- A larger bound on the number of things that are found. -/
private theorem Finds.mono {s : State} {v n n' : Nat} (h : Found s v n) (hn : n ≤ n') : Found s v n' :=
  let ⟨f, t, e, w, l⟩ := h; ⟨f, t, e, w, Nat.le_trans l hn⟩

/-- The search stops in the state `s`. -/
private theorem Finds.ends {s : State} {r : Nat} (some : s.used ≠ []) (nodup : s.used.Nodup) (len : s.used.length + r = X.W)
    (far : ∀ z, G.Cycle z → s.Allows z → X.W < G.size z) : Found s (stop (X.W - r)) 1 :=
  ⟨[], [s], .stop some nodup (by omega) far, by rw [show X.W - r = s.used.length by omega]; simp [worth], Nat.le_refl 1⟩

/-! ## Plans -/

/-- The levels after the one with `r` more edges. -/
private noncomputable def after (W : Nat) (cycle other stop : Nat → Nat) (r : Nat) : Levels :=
  Nat.rec .nil (fun r _ => levels W cycle other stop r) r

variable (X G cycle other stop) in
/-- The value of the state `T`, where the search goes on at the detector `c`, and `r` edges may follow after the next one. -/
private noncomputable def run (f : Eval) (r c T : Nat) : Nat :=
  f r (cycle (X.W - r)) (other (X.W - r)) (stop (X.W - r)) (after X.W cycle other stop r) (2 ^ (64 + c)) (2 * X.unit G c)
    (X.onesAt G c) (8 * X.onesAt G c) T

variable (X G M most cycle other stop) in
/-- `f` is right, as the value of a plan: if it is below `M.bad`, then it is the value of everything that a search finds.
These are at most `N` things. -/
private def Right (f : Eval) (N : Nat) : Prop :=
  ∀ {T r c s}, X.Stores G T s → c < X.m → (tot G.length fun j => ((G.detsAt j).testBit c).toNat) ≤ most →
    most < 2 ^ X.w - 1 → (G.syndrome (picked s.used)).testBit c = true → s.used.length + 1 + r = X.W →
    run X G cycle other stop f r c T < M.bad → ∃ n ≤ N, Found s (run X G cycle other stop f r c T) n

include room
/-- **Going on at a detector**, if the plan for the edges there is right. -/
private theorem goOn_right {f : Eval} {N : Nat} (hf : Right X G M most cycle other stop f N) {S : Site}
    (good : X.Good G most S) {T r : Nat} {s : State} (h : X.Stores G T s) (len : s.used.length + r = X.W)
    (small : goOn M f (after X.W cycle other stop r) S T < M.bad) :
    ∃ n ≤ N, Found s (goOn M f (after X.W cycle other stop r) S T) n := by
  cases good with
  | edge => exact absurd small (Nat.lt_irrefl _)
  | detector c hc few count =>
    have eq : goOn M f (after X.W cycle other stop r) (.detector (2 ^ (64 + c)) (2 * X.unit G c) (X.onesAt G c)
        (8 * X.onesAt G c)) T = if T &&& 2 ^ (64 + c) = 0 then M.bad
          else Nat.rec M.bad (fun r _ => run X G cycle other stop f r c T) r := by
      cases r with
      | zero => exact if_beq ..
      | succ r => cases r <;> exact if_beq ..
    rw [eq] at small ⊢
    split at small
    · exact absurd small (Nat.lt_irrefl _)
    · next bit =>
      rw [if_neg bit]
      cases r with
      | zero => exact absurd small (Nat.lt_irrefl _)
      | succ r =>
        refine hf h hc few count ?_ (by omega) small
        rw [← (h.read room (by omega)).detector c hc]
        rw [and_two_pow] at bit
        cases e : T.testBit (64 + c)
        · simp [e] at bit
        · rfl

/-- **Many edges are rejected at once.**  This is what the test says if `more` was added to the fields of all edges at the
violated detector `c`: none of the free edges there leads to a cycle with at most `r` more edges. -/
private theorem reject_right (masks : X.Masked G M) {T c r : Nat} {s : State} (h : X.Stores G T s)
    (violated : (G.syndrome (picked s.used)).testBit c = true) (len : s.used.length + r = X.W) {t more yes : Nat}
    (seven : more ≤ 7) (small : dead M t yes (t * r - more) (T + more * X.onesAt G c) < M.bad) :
    dead M t yes (t * r - more) (T + more * X.onesAt G c) = yes ∧ ∀ z, G.Cycle z → s.Allows z → X.W < G.size z := by
  have sum : more * X.onesAt G c = tot G.length fun j => (if (G.detsAt j).testBit c then more else 0) * 2 ^ X.place j := by
    rw [onesAt, ← tot_scale]; exact tot_congr fun j _ => by split <;> simp
  rw [sum] at small ⊢
  obtain ⟨value, many, none⟩ := dead_right room masks h (by omega) (fun j => by split <;> omega) small
  refine ⟨value, fun z hz allowed => Nat.lt_of_not_le fun size => ?_⟩
  have rest : excess X G t s = 0 := (tot_congr fun j hj => by
    split
    · exact Nat.sub_eq_zero_of_le (Nat.le_trans (Nat.le_add_right ..) (none j hj ‹_›))
    · rfl).trans (tot_zero _)
  cases r with
  | zero => exact absurd (too_many (t := t) (r := 0) room h len (by omega) hz allowed) (Nat.not_lt.2 size)
  | succ r =>
    obtain ⟨j, hj, hzj, new, free, at_c⟩ := exists_free h.nodup violated hz allowed
    have cover := coverage_at (m := X.m) h.nodup h.used hz allowed hzj new (r := r) (by omega) t
    have := none j hj free
    rw [if_pos at_c] at this
    have : ones X.m (G.detsAt j &&& G.syndrome (picked s.used)) = X.hits G (G.syndrome (picked s.used)) j := rfl
    have : (tot G.length fun i => if s.free i then
      ones X.m (G.detsAt i &&& G.syndrome (picked s.used)) - t else 0) = 0 := rest
    rw [Nat.mul_succ] at many
    omega

/-- **A cycle was found**, if a free edge `j` has exactly the violated detectors.  Then the search goes on without this
edge. -/
private theorem cycle_right (masks : X.Masked G M) {T j : Nat} {s : State} (h : X.Stores G T s)
    (len : s.used.length + 1 ≤ X.W) (hj : j < G.length)
    (last : T &&& (M.detectors + X.flag j) = 2 ^ 64 * G.detsAt j + X.flag j) :
    X.Stores G (T - X.flag j) (skip s j) ∧ Found (take s j) (if! (Nat.beq (T &&& M.observables) (X.flips G j))
      then other (s.used.length + 1) else cycle (s.used.length + 1)) 1 := by
  have read := h.read room (by omega)
  obtain ⟨free, same⟩ := read.last room masks (syndrome_small room h.nodup).1 hj last
  have taken := h.of_code free
  have closed : G.syndrome (picked (j :: s.used)) = 0 := by rw [syndrome_cons taken.nodup, same, Nat.xor_self]
  refine ⟨h.lock free, [j :: s.used], [], .closed (List.cons_ne_nil _ _) taken.nodup taken.used (by simp; omega) closed, ?_,
    Nat.le_refl 1⟩
  rw [if_beq]
  simp [worth, read.same_observables room masks h.nodup (h.free j free).2]

/-- **No other edge has to be tried.**  The free edges at `c` are rejected together. -/
private theorem low_right (masks : X.Masked G M) (t more : Nat) :
    Right X G M most cycle other stop (eval M site known (.low t more)) most := by
  intro T r c s h hc few count violated len small
  have eq : run X G cycle other stop (eval M site known (.low t more)) r c T =
    dead M t ((T &&& 8 * X.onesAt G c) % M.count * stop (X.W - r)) (t * (r + 1) - (more &&& 7))
      (T + (more &&& 7) * X.onesAt G c) := rfl
  rw [eq] at small ⊢
  obtain ⟨value, far⟩ := reject_right room masks h violated (by omega) Nat.and_le_right small
  rw [value, masks.count, (h.read room (by omega)).flags_count room (Nat.lt_of_le_of_lt few count)]
  -- the free edges at `c`
  let L := (List.range G.length).filter fun j => (G.detsAt j).testBit c && s.free j
  have mem {j : Nat} : j ∈ L ↔ j < G.length ∧ (G.detsAt j).testBit c = true ∧ s.free j = true := by simp [L]
  obtain ⟨stops, long, sizes, ex⟩ := Explored.rejected (G := G) (W := X.W) (s := s) (L := L) (List.nodup_range.filter _)
    h.nodup (by omega) (fun j hj => ⟨(mem.1 hj).2.2, (h.free j (mem.1 hj).2.2).2⟩) far fun z hz allowed => by
      obtain ⟨j, hj, hzj, _, free, at_c⟩ := exists_free h.nodup violated hz allowed
      exact ⟨j, mem.2 ⟨hj, at_c, free⟩, hzj⟩
  refine ⟨L.length, Nat.le_trans ?_ few, [], stops, ex, ?_, by simp [long]⟩
  · rw [← tot_count]; exact tot_mono fun j _ => by cases (G.detsAt j).testBit c <;> cases s.free j <;> decide
  · have : stops.map (fun t => stop t.used.length) = stops.map fun _ => stop (X.W - r) :=
      List.map_congr_left fun t ht => by rw [sizes t ht]; congr 1; omega
    rw [worth, this, List.map_const', List.sum_replicate_nat, long]; simp [L]

section
variable (sites : ∀ d, X.Good G most (site d))
include sites

/-- **The search turns** to another violated detector. -/
private theorem turn_right (c : D) {rest : Plan D K} {N : Nat}
    (ih : Right X G M most cycle other stop (eval M site known rest) N) :
    Right X G M most cycle other stop (eval M site known (.turn c rest)) N := by
  intro T r c' s h _ _ _ _ len small
  have eq : run X G cycle other stop (eval M site known (.turn c rest)) r c' T = Site.rec (motive := fun _ => Nat)
    (fun bit twice ones flags => if! (Nat.beq (T &&& bit) 0) then M.bad else eval M site known rest r (cycle (X.W - r))
      (other (X.W - r)) (stop (X.W - r)) (after X.W cycle other stop r) bit twice ones flags T)
    (fun _ _ _ _ _ => M.bad) (site c) := rfl
  rw [eq] at small ⊢
  have good := sites c
  generalize site c = S at good small ⊢
  cases good with
  | edge => exact absurd small (Nat.lt_irrefl _)
  | detector c hc few count =>
    dsimp only at small ⊢
    rw [if_beq] at small ⊢
    split at small
    · exact absurd small (Nat.lt_irrefl _)
    · next bit =>
      rw [if_neg bit]
      refine ih h hc few count ?_ len small
      rw [← (h.read room (by omega)).detector c hc]
      rw [and_two_pow] at bit
      cases e : T.testBit (64 + c)
      · simp [e] at bit
      · rfl

/-- **The search stops** after an edge, if the rest of the plan is right. -/
private theorem stop_right (masks : X.Masked G M) (e : D) (others : List D) (t : Nat) (heavy : List D) {rest : Plan D K}
    {N : Nat} (ih : Right X G M most cycle other stop (eval M site known rest) N) :
    Right X G M most cycle other stop (eval M site known (.stop e t heavy others rest)) (N + 1) := by
  intro T r c s h hc few count violated len small
  have eq : run X G cycle other stop (eval M site known (.stop e t heavy others rest)) r c T
    = use M site (2 ^ (64 + c)) (2 * X.unit G c) e others T fun T C => lighter M site t
      (dead M t (stop (X.W - r) + run X G cycle other stop (eval M site known rest) r c T)) heavy (t * r) C := rfl
  rw [eq] at small ⊢
  obtain ⟨j, C, free, locked, used, value⟩ := use_right room sites h (by omega) hc small
  rw [value] at small ⊢
  obtain ⟨value, many⟩ := lighter_right room sites masks used (by simp; omega) small
  rw [value] at small ⊢
  obtain ⟨n, le, found⟩ := ih locked hc few count violated len (Nat.lt_of_le_of_lt (Nat.le_add_left ..) small)
  have far (z : Choice) := too_many (z := z) room used (r := r) (by simp; omega) many
  exact ⟨1 + n, by omega, (Finds.ends (List.cons_ne_nil _ _) used.nodup (by simp; omega) far).split found⟩

/-- **The search gets stuck** after an edge. -/
private theorem stuck_right (masks : X.Masked G M) (e : D) (others : List D) (d : D) (t more : Nat) {rest : Plan D K}
    {N : Nat} (ih : Right X G M most cycle other stop (eval M site known rest) N) :
    Right X G M most cycle other stop (eval M site known (.stuck t more d e others rest)) (N + 1) := by
  intro T r c s h hc few count violated len small
  have eq : run X G cycle other stop (eval M site known (.stuck t more d e others rest)) r c T
    = use M site (2 ^ (64 + c)) (2 * X.unit G c) e others T fun T C => stuckAt M t more r
      (stop (X.W - r) + run X G cycle other stop (eval M site known rest) r c T) (site d) C := rfl
  rw [eq] at small ⊢
  obtain ⟨j, C, free, locked, used, value⟩ := use_right room sites h (by omega) hc small
  rw [value] at small ⊢
  have good := sites d
  generalize site d = S at good small ⊢
  cases good with
  | edge => exact absurd small (Nat.lt_irrefl _)
  | detector d hd =>
    have eq (yes : Nat) :
        stuckAt M t more r yes (.detector (2 ^ (64 + d)) (2 * X.unit G d) (X.onesAt G d) (8 * X.onesAt G d)) C =
          if C &&& 2 ^ (64 + d) = 0 then M.bad
          else dead M t yes (t * r - (more &&& 7)) (C + (more &&& 7) * X.onesAt G d) := if_beq ..
    rw [eq] at small ⊢
    split at small
    · exact absurd small (Nat.lt_irrefl _)
    · next bit =>
      rw [if_neg bit]
      have open' : (G.syndrome (picked (take s j).used)).testBit d = true := by
        rw [← (used.read room (by simp; omega)).detector d hd]
        rw [and_two_pow] at bit
        cases e : C.testBit (64 + d)
        · simp [e] at bit
        · rfl
      obtain ⟨value, far⟩ := reject_right room masks used open' (by simp; omega) Nat.and_le_right small
      rw [value] at small ⊢
      obtain ⟨n, le, found⟩ := ih locked hc few count violated len (Nat.lt_of_le_of_lt (Nat.le_add_left ..) small)
      exact ⟨1 + n, by omega, (Finds.ends (List.cons_ne_nil _ _) used.nodup (by simp; omega) far).split found⟩

/-- **A second edge completes a cycle**, and without it the search stops after the first one. -/
private theorem close_right (masks : X.Masked G M) (e : D) (others : List D) (f : D) (t : Nat) {rest : Plan D K} {N : Nat}
    (ih : Right X G M most cycle other stop (eval M site known rest) N) :
    Right X G M most cycle other stop (eval M site known (.close e others f t rest)) (N + 2) := by
  intro T r c s h hc few count violated len small
  have eq : run X G cycle other stop (eval M site known (.close e others f t rest)) r c T
    = use M site (2 ^ (64 + c)) (2 * X.unit G c) e others T fun T C => closeBy M t
      (stop (X.W - r) + run X G cycle other stop (eval M site known rest) r c T) (t * r) (after X.W cycle other stop r)
      (site f) C := rfl
  rw [eq] at small ⊢
  obtain ⟨j, C, free, locked, used, value⟩ := use_right room sites h (by omega) hc small
  rw [value] at small ⊢
  have good := sites f
  generalize site f = S at good small ⊢
  cases good with
  | detector => exact absurd small (Nat.lt_irrefl _)
  | edge i hi =>
    have eq (yes : Nat) : closeBy M t yes (t * r) (after X.W cycle other stop r) (.edge (2 ^ 64 * G.detsAt i + X.flag i)
        (X.place i) (X.flips G i) (X.flag i) (X.flips G i + X.units G (G.detsAt i))) C
      = if C &&& (M.detectors + X.flag i) = 2 ^ 64 * G.detsAt i + X.flag i then
          Nat.rec M.bad (fun r _ => if! (Nat.beq (C &&& M.observables) (X.flips G i)) then other (X.W - r)
            else cycle (X.W - r)) r + dead M t yes (t * r) (C - X.flag i) else M.bad := by
      cases r with
      | zero => exact if_beq ..
      | succ r => cases r <;> exact if_beq ..
    rw [eq] at small ⊢
    split at small
    · next last =>
      rw [if_pos last]
      cases r with
      | zero => exact absurd (Nat.lt_of_le_of_lt (Nat.le_add_right ..) small) (Nat.lt_irrefl _)
      | succ r =>
        obtain ⟨apart, closed⟩ := cycle_right (cycle := cycle) (other := other) (stop := stop) room masks used
          (by simp; omega) hi last
        obtain ⟨value, many⟩ := lighter_right (heavy := []) room sites masks apart (by simp; omega)
          (Nat.lt_of_le_of_lt (Nat.le_add_left ..) small)
        have value : dead M t _ (t * (r + 1)) (C - X.flag i) = _ := value
        rw [value] at small ⊢
        obtain ⟨n, le, found⟩ := ih locked hc few count violated len
          (Nat.lt_of_le_of_lt (Nat.le_trans (Nat.le_add_left ..) (Nat.le_add_left ..)) small)
        have far (z : Choice) := too_many (z := z) room apart (r := r + 1) (by simp; omega) many
        have ends := Finds.ends (cycle := cycle) (other := other) (stop := stop) (s := skip (take s j) i)
          (List.cons_ne_nil _ _) used.nodup (by simp; omega) far
        rw [show (take s j).used.length + 1 = X.W - r by simp; omega] at closed
        refine ⟨1 + 1 + n, by omega, ?_⟩
        rw [← Nat.add_assoc]
        exact (closed.split ends).split found
    · exact absurd small (Nat.lt_irrefl _)

/-- **Every plan is right**, by induction. -/
private theorem eval_right (masks : X.Masked G M) (states : ∀ k, (known k).Valid X G cycle other stop) (p : Plan D K) :
    Right X G M most cycle other stop (eval M site known p) (Plan.leaves known most p) := by
  induction p with
  | done =>
    intro T r c s h hc _ _ violated len small
    have eq : run X G cycle other stop (eval M site known .done) r c T
      = if T &&& 8 * X.onesAt G c = 0 then 0 else M.bad := if_beq ..
    rw [eq] at small ⊢
    split at small
    · next none =>
      rw [if_pos none]
      refine ⟨0, Nat.le_refl 0, [], [], .none fun z hz allowed => ?_, rfl, Nat.le_refl 0⟩
      obtain ⟨j, hj, _, _, free, at_c⟩ := exists_free h.nodup violated hz allowed
      rw [(h.read room (by omega)).flags_none room none hj at_c] at free; cases free
    · exact absurd small (Nat.lt_irrefl _)
  | low t more => exact low_right room masks t more
  | turn c rest ih => exact turn_right room sites c ih
  | plain e t rest ih => exact stop_right room sites masks e [] t [] ih
  | stop e t heavy others rest ih => exact stop_right room sites masks e others t heavy ih
  | stuck t more d e others rest ih => exact stuck_right room sites masks e others d t more ih
  | close e others f t rest ih => exact close_right room sites masks e others f t ih
  | cycle e rest ih =>
    intro T r c s h hc few count violated len small
    have eq : run X G cycle other stop (eval M site known (.cycle e rest)) r c T = Site.rec (motive := fun _ => Nat)
      (fun _ _ _ _ => M.bad) (fun mask _ flips flag _ => if! (Nat.beq (T &&& (M.detectors + flag)) mask) then
        (if! (Nat.beq (T &&& M.observables) flips) then other (X.W - r) else cycle (X.W - r))
          + run X G cycle other stop (eval M site known rest) r c (T - flag) else M.bad) (site e) := rfl
    rw [eq] at small ⊢
    have good := sites e
    generalize site e = S at good small ⊢
    cases good with
    | detector => exact absurd small (Nat.lt_irrefl _)
    | edge j hj =>
      dsimp only at small ⊢
      rw [if_beq] at small ⊢
      split at small
      · next last =>
        rw [if_pos last]
        obtain ⟨locked, closed⟩ :=
          cycle_right (cycle := cycle) (other := other) (stop := stop) room masks h (by omega) hj last
        obtain ⟨n, le, found⟩ := ih locked hc few count violated len (Nat.lt_of_le_of_lt (Nat.le_add_left ..) small)
        rw [show s.used.length + 1 = X.W - r by omega] at closed
        exact ⟨1 + n, by show _ ≤ Plan.leaves known most rest + 1; omega, closed.split found⟩
      · exact absurd small (Nat.lt_irrefl _)
  | go e others d kids rest ihk ihr =>
    intro T r c s h hc few count violated len small
    have eq : run X G cycle other stop (eval M site known (.go e others d kids rest)) r c T
      = use M site (2 ^ (64 + c)) (2 * X.unit G c) e others T fun T C =>
        goOn M (eval M site known kids) (after X.W cycle other stop r) (site d) C
          + run X G cycle other stop (eval M site known rest) r c T := rfl
    rw [eq] at small ⊢
    obtain ⟨j, C, free, locked, used, value⟩ := use_right room sites h (by omega) hc small
    rw [value] at small ⊢
    obtain ⟨n₁, le₁, found₁⟩ := goOn_right room ihk (sites d) used (r := r) (by simp; omega)
      (Nat.lt_of_le_of_lt (Nat.le_add_right ..) small)
    obtain ⟨n₂, le₂, found₂⟩ := ihr locked hc few count violated len (Nat.lt_of_le_of_lt (Nat.le_add_left ..) small)
    exact ⟨n₁ + n₂, by show _ ≤ Plan.leaves known most kids + Plan.leaves known most rest; omega, found₁.split found₂⟩
  | known e others k rest ih =>
    intro T r c s h hc few count violated len small
    have eq : run X G cycle other stop (eval M site known (.known e others k rest)) r c T
      = use M site (2 ^ (64 + c)) (2 * X.unit G c) e others T fun T C => if! (Nat.beq C (known k).state) then
        if! (Nat.beq r (known k).r) then (known k).value + run X G cycle other stop (eval M site known rest) r c T
        else M.bad else M.bad := rfl
    rw [eq] at small ⊢
    obtain ⟨j, C, free, locked, used, value⟩ := use_right room sites h (by omega) hc small
    rw [value, if_beq, if_beq] at small ⊢
    split at small
    · next state =>
      rw [if_pos state]
      split at small
      · next left =>
        rw [if_pos left]
        obtain ⟨n, le, found⟩ := ih locked hc few count violated len (Nat.lt_of_le_of_lt (Nat.le_add_left ..) small)
        have here := states k _ (state ▸ used) (List.cons_ne_nil _ _) (by simp; omega)
        exact ⟨(known k).count + n, by show _ ≤ (known k).count + Plan.leaves known most rest; omega, here.split found⟩
      · exact absurd small (Nat.lt_irrefl _)
    · exact absurd small (Nat.lt_irrefl _)

end

/-- **Soundness of the program**, for a state where the search goes on at a detector.  The result is a known state. -/
theorem evalAt_sound (masks : X.Masked G M) (sites : ∀ d, X.Good G most (site d))
    (states : ∀ k, (known k).Valid X G cycle other stop) {c : D} {kids : Plan D K} {r C v n : Nat}
    (hv : evalAt M site known c kids (levels X.W cycle other stop r) C = v) (small : v < M.bad)
    (hn : Plan.leaves known most kids ≤ n) : Known.Valid X G cycle other stop ⟨r, C, v, n⟩ := by
  intro s h _ len
  have eq : evalAt M site known c kids (levels X.W cycle other stop r) C
    = goOn M (eval M site known kids) (after X.W cycle other stop r) (site c) C := by cases r <;> rfl
  subst hv
  rw [eq] at small ⊢
  obtain ⟨n', le, found⟩ := goOn_right room (eval_right room sites masks states kids) (sites c) h len small
  exact found.mono (Nat.le_trans le hn)

omit room in
/-- The state after the first edge `j`, if all other edges are free. -/
theorem first_stores {X : Layout} {G : Graph} {j : Nat} {q : Cand} (h : X.First G j q) :
    X.Stores G (tot G.length X.flag - q.flag + q.add) ⟨[j], fun i => decide (i < G.length) && decide (i ≠ j)⟩ := by
  have start : X.Stores G (tot G.length X.flag) ⟨[], fun i => decide (i < G.length)⟩ := {
    code := by
      simp only [Layout.code, syndrome_nil, units_zero, List.map_nil, List.sum_nil, Nat.zero_add]
      exact tot_congr fun i hi => by simp [hi]
    nodup := List.nodup_nil
    used := fun i hi => by cases hi
    free := fun i hi => ⟨of_decide_eq_true hi, List.not_mem_nil⟩ }
  have free : decide (j < G.length) = true := decide_eq_true h.inside
  have taken := start.taken (j := j) free
  rw [syndrome_nil, Nat.zero_and, units_zero, Nat.mul_zero, Nat.add_zero] at taken
  rw [h.flag, h.add, taken]
  exact start.of_code (j := j) free

end Forest
end LerProof
