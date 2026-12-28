import LerProof.ToldWeights
import LerProof.ToldSplit
import LerProof.AnyDecoder
/-!
# The lower end for every decoder of a circuit, with marks outside of the strip

`Balance.Facts` pays the prices of the walks, and `Pool.Facts` says that the marks and shares of their runs are right.  Here the marks are
connected with the symptoms of a circuit: each symptom has some marks, which are parts of its probability (`Pool.splitsOk`), a mark flips
what its edge flips and what the outside event with its number flips, and the event 0 flips nothing.  Then each decoder of all detectors
is wrong for one of the two parts of a walk, and its rate is at least the weight of the walks minus their prices (`Pool.Facts.floor_every`).
-/
namespace LerProof
open DecoderProof
namespace Grid
namespace Pool
open Tables (cut)
variable (P : Pool)

/-- What the edge with this number flips; the number 0 stands for no edge. -/
def flipN (spots : Nat) : Nat → Nat
  | 0 => 0
  | e + 1 => P.sheet.spotAt spots (P.sheet.one e) ^^^ P.sheet.spotAt spots (P.sheet.two e)
def turnN : Nat → Nat
  | 0 => 0
  | e + 1 => P.sheet.sideAt (P.sheet.one e) ^^^ P.sheet.sideAt (P.sheet.two e)

/-- The mark `i` flips what the symptom flips; `out` has the detectors of the events. -/
noncomputable def signOk (spots : Nat) (out : Tree Nat) (g : Edge) (i : Nat) : Bool :=
  Nat.beq g.dets (P.flipN spots (P.edgeNo i) ^^^ out.get (P.eventNo i)) && Nat.beq g.obs (P.turnN (P.edgeNo i))

/-- The marks from number `i` on belong to the symptoms of the list, as many as `ks` says, and those of a symptom are together not more
likely than `w (1 - w)`, where `w` is the sum of the probabilities of the faults with this symptom. -/
noncomputable def splitsFrom (spots den : Nat) (out : Tree Nat) : Nat → Graph → List Nat → Bool
  | i, [], [] => Nat.beq i P.count
  | i, g :: G, k :: ks => (List.range' i k).all (P.signOk spots out g) && Nat.ble (2 * g.w) den &&
      Nat.ble (((List.range' i k).map P.rate).sum * (den * den)) (2 ^ P.sheet.κ * (g.w * (den - g.w))) &&
        splitsFrom spots den out (i + k) G ks
  | _, _, _ => false

/-- **The check that the marks are parts of the symptoms.** -/
noncomputable def splitsOk (spots den : Nat) (out : Tree Nat) (G : Graph) (ks : List Nat) : Bool :=
  Nat.blt 0 den && Nat.beq (out.get 0) 0 && Nat.beq (P.events >>> (20 * P.count)) 0 && P.splitsFrom spots den out 0 G ks

/-- The marks from number `i` on with the numbers of their symptoms, from `h` on. -/
def split : Nat → Nat → List Nat → List (Rat × Nat)
  | _, _, [] => []
  | i, h, k :: ks => (List.range' i k).map (fun x => (P.μ x, h)) ++ split (i + k) (h + 1) ks

variable {P}

/-- What the check says about each mark: its probability, its detectors and observables. -/
private theorem split_facts {spots den : Nat} {out : Tree Nat} {G : Graph} {ks : List Nat} {i : Nat}
    (h : P.splitsFrom spots den out i G ks = true) (A : Graph) :
    i ≤ P.count ∧ (P.split i A.length ks).map (·.1) = (List.range' i (P.count - i)).map P.μ ∧
    (P.split i A.length ks).map (fun a => ((A ++ G).map (·.dets)).getD a.2 0) =
      (List.range' i (P.count - i)).map (fun x => P.flipN spots (P.edgeNo x) ^^^ out.get (P.eventNo x)) ∧
    (P.split i A.length ks).map (fun a => ((A ++ G).map (·.obs)).getD a.2 0) =
      (List.range' i (P.count - i)).map (fun x => P.turnN (P.edgeNo x)) ∧
    ∀ a ∈ P.split i A.length ks, A.length ≤ a.2 ∧ a.2 < (A ++ G).length := by
  induction G generalizing i ks A with
  | nil => cases ks with
    | nil => rw [splitsFrom, Nat.beq_eq] at h; subst h; simp [split]
    | cons k ks => simp [splitsFrom] at h
  | cons g G ih => cases ks with
    | nil => simp [splitsFrom] at h
    | cons k ks =>
      simp only [splitsFrom, Bool.and_eq_true, List.all_eq_true] at h
      obtain ⟨⟨⟨sign, _⟩, _⟩, rest⟩ := h
      obtain ⟨le, a, b, c, d⟩ := ih rest (A ++ [g])
      rw [List.length_append, List.length_singleton] at a b c d
      rw [List.append_assoc, List.singleton_append] at b c d
      have range : List.range' i (P.count - i) = List.range' i k ++ List.range' (i + k) (P.count - (i + k)) := by
        rw [List.range'_append_1]; congr 1; omega
      have at_ (f : Edge → Nat) : ((A ++ g :: G).map f).getD A.length 0 = f g := by
        rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_append_right (Nat.le_refl _), Nat.sub_self]; rfl
      have sign (x : Nat) (hx : x ∈ List.range' i k) := sign x hx
      simp only [signOk, Bool.and_eq_true, Nat.beq_eq] at sign
      refine ⟨by omega, ?_, ?_, ?_, ?_⟩
      · rw [split, List.map_append, List.map_map, a, range, List.map_append]; rfl
      · rw [split, List.map_append (l₁ := (List.range' i k).map _), List.map_map, b, range, List.map_append (l₁ := List.range' i k)]
        congr 1
        exact List.map_congr_left fun x hx => (at_ Edge.dets).trans (sign x hx).1
      · rw [split, List.map_append (l₁ := (List.range' i k).map _), List.map_map, c, range, List.map_append (l₁ := List.range' i k)]
        congr 1
        exact List.map_congr_left fun x hx => (at_ Edge.obs).trans (sign x hx).2
      · intro x hx
        rcases List.mem_append.1 hx with hx | hx
        · obtain ⟨y, _, rfl⟩ := List.mem_map.1 hx
          exact ⟨Nat.le_refl _, by simp⟩
        · have := d x hx
          exact ⟨by omega, this.2⟩

/-- The marks of a symptom are not more likely than the symptom. -/
private theorem split_le {spots den : Nat} (pos : 0 < den) {out : Tree Nat} {G : Graph} {ks : List Nat} {i : Nat}
    (h : P.splitsFrom spots den out i G ks = true) (A : Graph) (j : Nat) :
    (A.length ≤ j → amountOf (P.split i A.length ks) j ≤ priceOf (A ++ G) den j * (1 - priceOf (A ++ G) den j) ∧
      priceOf (A ++ G) den j ≤ 1 / 2) ∧
      (j < A.length → amountOf (P.split i A.length ks) j = 0) := by
  have same (l : List Nat) (h : Nat) (v : Nat) : amountOf (l.map fun x => (P.μ x, h)) v = if h = v then rsum l P.μ else 0 := by
    rw [amountOf, rsum_map]
    by_cases e : h = v
    · rw [if_pos e]; exact rsum_congr fun _ _ => if_pos e
    · rw [if_neg e]; exact rsum_zeros fun _ _ => if_neg e
  have over {G : Graph} {j : Nat} (h : G.length ≤ j) : priceOf G den j = 0 := by
    rw [priceOf, List.getD_eq_getElem?_getD, List.getElem?_eq_none (by simpa using h)]
    show ((0 : Nat) : Rat) / den = 0
    rw [show ((0 : Nat) : Rat) = 0 from rfl, Rat.div_def, Rat.zero_mul]
  induction G generalizing i ks A with
  | nil => cases ks with
    | nil =>
      refine ⟨fun hj => ?_, fun _ => rfl⟩
      rw [over (by simpa using hj)]
      exact ⟨by rw [split, amountOf, rsum_nil, Rat.zero_mul]; exact Rat.le_refl, by grind⟩
    | cons k ks => simp [splitsFrom] at h
  | cons g G ih => cases ks with
    | nil => simp [splitsFrom] at h
    | cons k ks =>
      simp only [splitsFrom, Bool.and_eq_true, Nat.ble_eq] at h
      obtain ⟨⟨⟨_, half⟩, le⟩, rest⟩ := h
      have ih := ih rest (A ++ [g])
      rw [List.length_append, List.length_singleton, List.append_assoc, List.singleton_append] at ih
      have parts : amountOf (P.split i A.length (k :: ks)) j =
          (if A.length = j then rsum (List.range' i k) P.μ else 0) + amountOf (P.split (i + k) (A.length + 1) ks) j := by
        rw [split, amountOf, rsum_append, ← amountOf, ← amountOf, same]
      rw [parts]
      refine ⟨fun hj => ?_, fun hj => by rw [if_neg (by omega), ih.2 (by omega), Rat.add_zero]⟩
      rcases Nat.lt_or_ge A.length j with lt | ge
      · rw [if_neg (by omega), Rat.zero_add]; exact ih.1 lt
      · obtain rfl : j = A.length := by omega
        rw [if_pos rfl, ih.2 (by omega), Rat.add_zero]
        have at_ : priceOf (A ++ g :: G) den A.length = (g.w : Rat) / den := by
          rw [priceOf, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_append_right (Nat.le_refl _), Nat.sub_self]; rfl
        rw [at_]
        have := Sheet.price_le (κ := P.sheet.κ) pos half le
        refine ⟨?_, this.1⟩
        show rsum _ (fun x => (P.rate x : Rat) * unitOf P.sheet.κ) ≤ _
        rw [rsum_cast]; exact this.2

/-- What the kernel has checked about a circuit in which each noisy operation has one fault, and about the list of its symptoms. -/
structure Marked (P : Pool) (spots : Nat) (C : Circuit) (G : Graph) : Prop where
  splits : ∃ (out : Tree Nat) (ks : List Nat), P.splitsOk spots C.den out G ks = true
  single : C.ops.all Op.single = true
  swept : ∃ (W : Sweep) (A m n X Z : Nat) (accs : List Nat), W.Read C ∧ W.Rows A m 0 G ∧ W.accountsOk A m C.den n accs = true ∧
    W.Stretches C.den C.ops X Z accs n

/-- The marks of a run and those of its partners have the same events. -/
theorem Facts.even (F : P.Facts) (out : Nat → Nat) (zero : out 0 = 0) (s : Nat) {r : Step} (hr : r ∈ (P.told s).steps) :
    xorOf (fun i => out (P.eventNo i)) r.marks = xorOf (fun i => out (P.eventNo i)) r.others := by
  have key (l : List Nat) : xorOf (fun i => out (P.eventNo i)) l = xorOf out ((l.map P.eventNo).filter fun o => !Nat.beq o 0) := by
    induction l with
    | nil => rfl
    | cons a l ih =>
      show out (P.eventNo a) ^^^ xorOf _ l = _
      rw [ih, List.map_cons, List.filter_cons]
      cases e : Nat.beq (P.eventNo a) 0 with
      | true => rw [Nat.eq_of_beq_eq_true e, zero, Nat.zero_xor]; rfl
      | false => rfl
  obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hr
  show xorOf _ x.pick.marks = xorOf _ x.pick.others
  rcases (F.item hx).partner with ⟨o, _, none, _⟩ | ⟨c, o, ne, events, _⟩
  · rw [o, key, show (x.pick.marks.map P.eventNo).filter (fun o => !Nat.beq o 0) = [] from List.filter_eq_nil_iff.2 fun e he => by
      obtain ⟨m, hm, rfl⟩ := List.mem_map.1 he
      rw [none m hm]; decide]
    rfl
  · rw [o, key, events]; rfl

/-- The names of the marks. -/
private theorem named_of (F : P.Facts) (f : P.sheet.Facts) {spots : Nat} {out : Tree Nat} (zero : out.get 0 = 0)
    {dets obs : List Nat} (hd : ∀ i, dets.getD i 0 = P.flipN spots (P.edgeNo i) ^^^ out.get (P.eventNo i))
    (ho : ∀ i, obs.getD i 0 = P.turnN (P.edgeNo i)) :
    Told.Named P.sheet.grid P.told P.edge dets obs (P.sheet.spotAt spots) P.sheet.sideAt
      (fun e => P.sheet.spotAt spots (P.sheet.one e) ^^^ P.sheet.spotAt spots (P.sheet.two e))
      (fun e => P.sheet.sideAt (P.sheet.one e) ^^^ P.sheet.sideAt (P.sheet.two e)) (fun i => out.get (P.eventNo i)) := by
  have at_ {a : Arc} (ha : a ∈ P.sheet.grid.arcs) :
      P.sheet.one a.edge = a.tail ∧ P.sheet.two a.edge = a.head ∨ P.sheet.one a.edge = a.head ∧ P.sheet.two a.edge = a.tail := by
    obtain ⟨x, hx, ha⟩ := List.mem_flatMap.1 ha
    exact (Sheet.known_ends (f.arc hx ha).known).imp id fun e => e.2
  refine ⟨fun i => ?_, fun i => ?_, fun a ha => ?_, fun a ha => ?_, ?_, ?_, fun s r hr => F.even (fun o => out.get o) zero s hr⟩
  · rw [hd, edge]
    cases P.edgeNo i with
    | zero => rfl
    | succ e => show _ = (_ ^^^ 0) ^^^ _; rw [Nat.xor_zero]; rfl
  · rw [ho, edge]
    cases P.edgeNo i with
    | zero => rfl
    | succ e => show _ = _ ^^^ 0; rw [Nat.xor_zero]; rfl
  · rcases at_ ha with ⟨u, v⟩ | ⟨u, v⟩
    · rw [u, v]
    · rw [u, v, Nat.xor_comm]
  · rcases at_ ha with ⟨u, v⟩ | ⟨u, v⟩
    · rw [u, v]
    · rw [u, v, Nat.xor_comm]
  · have out (x : Nat) (hx : P.sheet.n ≤ x) : P.sheet.spotAt spots x = 0 := by
      have : Nat.blt x P.sheet.n = false := Bool.eq_false_iff.2 fun e => by rw [Nat.blt_eq] at e; omega
      rw [Sheet.spotAt, this]; rfl
    exact (out _ (Nat.le_succ _)).trans (out _ (Nat.le_refl _)).symm
  · show P.sheet.sideAt (P.sheet.n + 1) ≠ P.sheet.sideAt P.sheet.n
    have side : P.sheet.sideAt P.sheet.n = 0 := by
      have : Nat.beq P.sheet.n (P.sheet.n + 1) = false := Bool.eq_false_iff.2 fun e => absurd (Nat.eq_of_beq_eq_true e) (by omega)
      rw [Sheet.sideAt, this]; rfl
    rw [side, Sheet.sideAt, Nat.beq_refl]; exact Nat.one_ne_zero

/-- The doors of the walks with marks are doors. -/
theorem Facts.doors (F : P.Facts) (s : Nat) : P.sheet.grid.DoorOk (P.told.plan P.μ) (P.told.plan P.μ s) := by
  have d := F.route.door (calm := P.route.calm) F.sheet s
  refine ⟨d.back, d.ahead, d.still, d.calm, fun r hr => ?_⟩
  obtain ⟨r', hr', rfl⟩ := List.mem_map.1 hr
  obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hr'
  obtain ⟨hg, hl⟩ := item_mem hx
  have l := d.runs (P.route.leg P.route.calm s x.fan x.lot) (List.mem_flatMap.2 ⟨_, hg, List.mem_map_of_mem hl⟩)
  exact ⟨l.some, l.path, l.need, l.hold, l.back, l.ahead⟩

/-- **Every decoder is wrong at least so often**, for a circuit in which each noisy operation has one fault. -/
theorem Facts.floor_single {B : Balance} (prices : B.Facts) (route : P.route = B.route) (F : P.Facts)
    (free : (P.crew B.start).held = 0) {spots : Nat} {C : Circuit} {G : Graph} (marks : P.Marked spots C G) (D : Nat → Nat) :
    (B.floorN : Rat) * unitOf B.unit ≤ C.ler D := by
  obtain ⟨W, A, m, n, X, Z, accs, h₁, h₂, h₃, h₄⟩ := marks.swept
  obtain ⟨out, ks, h⟩ := marks.splits
  simp only [splitsOk, Bool.and_eq_true, Nat.blt_eq, Nat.beq_eq] at h
  obtain ⟨⟨⟨pos, zero⟩, few⟩, h⟩ := h
  have le (j : Nat) := (split_le pos h [] j).1 (Nat.zero_le _)
  obtain ⟨_, rates, dets, obs, inside⟩ := split_facts h []
  rw [List.length_nil, Nat.sub_zero] at rates dets obs
  rw [List.nil_append] at dets obs
  rw [List.nil_append, List.length_nil] at inside
  have over {i : Nat} (hi : P.count ≤ i) : P.edgeNo i = 0 ∧ P.eventNo i = 0 ∧ P.μ i = 0 := by
    have marks := F.marks
    simp only [marksOk, Bool.and_eq_true, Nat.beq_eq] at marks
    refine ⟨(F.mark i).1 hi, Sheet.cut_zero few hi, ?_⟩
    rw [μ, rate, Sheet.cut_zero marks.1.1.1.2 hi]; exact Rat.zero_mul _
  have getD {α : Type} (d : α) (f : Nat → α) (hf : ∀ i, P.count ≤ i → f i = d) (i : Nat) :
      ((List.range' 0 P.count).map f).getD i d = f i := by
    rw [List.getD_eq_getElem?_getD, List.getElem?_map]
    by_cases hi : i < P.count
    · rw [List.getElem?_range' hi]; simp
    · rw [List.getElem?_eq_none (by simpa using hi), hf i (Nat.le_of_not_lt hi)]; rfl
  refine Sweep.floor_split h₁ h₂ h₃ h₄ marks.single (l := P.split 0 0 ks) (fun a ha => ?_) (fun a ha => (inside a ha).2) (fun j => (le j).2)
    (fun j => (le j).1) (fun D => ?_) D
  · have : a.1 ∈ (P.split 0 0 ks).map (·.1) := List.mem_map_of_mem ha
    rw [rates] at this
    obtain ⟨i, _, e⟩ := List.mem_map.1 this
    exact e ▸ F.unit i
  rw [rates, dets, obs]
  have law : Product (Ex ((List.range' 0 P.count).map P.μ)) P.μ := by
    have := Product.ofEx (ps := (List.range' 0 P.count).map P.μ) fun p hp => by
      obtain ⟨i, _, rfl⟩ := List.mem_map.1 hp; exact F.unit i
    rwa [show (fun i => ((List.range' 0 P.count).map P.μ).getD i 0) = P.μ from funext (getD 0 P.μ fun i hi => (over hi).2.2)] at this
  have N := named_of F F.sheet zero (spots := spots) (dets := (List.range' 0 P.count).map fun x => P.flipN spots (P.edgeNo x) ^^^
      out.get (P.eventNo x)) (obs := (List.range' 0 P.count).map fun x => P.turnN (P.edgeNo x))
    (getD 0 _ fun i hi => by rw [(over hi).1, (over hi).2.1, zero]; exact Nat.xor_zero _) (getD 0 _ fun i hi => by rw [(over hi).1]; rfl)
  have ok := prices.start
  simp only [Balance.startOk, Bool.and_eq_true, Nat.blt_eq, Nat.beq_eq] at ok
  have doors (s : Nat) : P.sheet.grid.DoorOk (P.told.plan P.μ) (P.told.plan P.μ s) := F.doors s
  have near : (P.told B.start).place = P.sheet.grid.near := by
    show (P.route.stop B.start).place = P.route.sheet.n + 1
    rw [route]; exact ok.1.1.1.1.2
  have none : (P.told B.start).held = none := by show named (P.crew B.start).held = _; rw [free]; rfl
  have self : B.start ∈ P.sib B.start := (F.gates B.start).2 (by rw [route]; exact ok.1.1.1.1.1.2)
  have fares : (P.route.sheet.book.fares P.route.sheet.grid).Ok P.route.sheet.grid P.route.sheet.π := by
    rw [route]; exact prices.account.fares_ok
  have floor := Told.Weights.floor F.weights law (𝓟 := P.sheet.book.fares P.sheet.grid) fares doors near none self
    (wrong := fun y => D (pick _ y) ≠ pick _ y)
    (fun w go y => N.errs F.sheet.grid_ok doors F.shared F.sited near none go D y) (B.start + 1)
  refine prices.table_le (law.nonneg fun y => ind_nonneg _) (Rat.le_trans (le_of_eq ?_) floor)
  have key := Told.merge_toll (T := P.told) (D := P.route.plan B.route.calm) (μ := P.μ) (Λ := P.route.lanes) (𝓖 := P.sheet.grid)
    ((P.sheet.book.fares P.sheet.grid).meter P.sheet.grid P.sheet.π) (fun s => ⟨rfl, rfl, rfl⟩) (F.merges B.route.calm)
    P.sheet.grid.far (B.start + 1) B.start 0
  refine Eq.trans ?_ key
  show _ = rsum ((P.route.plan B.route.calm).walks P.route.sheet.grid.far (B.start + 1) B.start) fun w => Plan.lane P.route.lanes w 0 *
    (1 - P.route.sheet.grid.toll (P.route.plan B.route.calm)
      ((P.route.sheet.book.fares P.route.sheet.grid).meter P.route.sheet.grid P.route.sheet.π) B.start w)
  rw [route]; rfl

/-- **The checks of the kernel for the marks and shares**, in any number of theorems, for a route with checked prices. -/
theorem facts {B : Balance} (prices : B.Facts) (route : P.route = B.route) (gates : ∀ s < P.route.count, P.gateOk s = true)
    (crews : ∀ i < P.crewCount, P.crewOk i (P.crews.get i) = true) (bonds : P.bondsOk = true) (marks : P.marksOk = true) : P.Facts :=
  ⟨by rw [route]; exact prices.account.route, by show P.route.sheet.Facts; rw [route]; exact prices.account.sheet,
    by rw [route]; exact prices.account.ruler, by rw [route]; exact prices.account.start, gates, crews, bonds, marks⟩

/-- **Every decoder is wrong at least with the probability `x / y`**, also one that reads all detectors.  `C'` is a circuit with no more
noise than `C`, in which each noisy operation has one fault. -/
theorem Facts.floor_every {B : Balance} (prices : B.Facts) (route : P.route = B.route) (F : P.Facts)
    (free : (P.crew B.start).held = 0) {spots x y : Nat} {C C' : Circuit} {G : Graph} (marks : P.Marked spots C' G)
    (more : More C.den C.ops C'.den C'.ops) (detectors : C'.detectors = C.detectors) (observables : C'.observables = C.observables)
    (pos : 0 < y) (value : x * 2 ^ B.unit ≤ y * B.floorN) (D : Nat → Nat) : (x : Rat) / y ≤ C.ler D :=
  Balance.fraction (F.floor_single prices route free marks) more detectors observables pos value D

end Pool
end Grid
end LerProof
