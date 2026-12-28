import LerProof.EveryResults
/-!
# The errors of a memory, layer by layer

Going backwards through `memory d r a b`, each layer of noise adds its errors to the accounts of the steps that they make.  The
result (`memory_follows`) lists every place of an `X` once, by its round, its step and its qubit, with the weight of the errors
that have an `X` there.
-/
namespace LerProof.Memory
open DecoderProof Track

/-! ## Sums over lists -/

/-- A sum over different entries is at most the sum over a list that has all entries which count. -/
theorem sum_le_of_mem {α : Type} [DecidableEq α] {l l' : List α} (nodup : l.Nodup) {f : α → Nat} (mem : ∀ x ∈ l, f x ≠ 0 → x ∈ l') :
    (l.map f).sum ≤ (l'.map f).sum := by
  induction l generalizing l' with
  | nil => simp
  | cons x l ih =>
    obtain ⟨new, nodup⟩ := List.nodup_cons.1 nodup
    rw [List.map_cons, List.sum_cons]
    by_cases h : f x = 0
    · rw [h, Nat.zero_add]; exact ih nodup fun y hy => mem y (.tail _ hy)
    · have hx := mem x (.head _) h
      have split : (l'.map f).sum = f x + ((l'.erase x).map f).sum := by
        rw [((List.perm_cons_erase hx).map f).sum_nat, List.map_cons, List.sum_cons]
      rw [split]
      exact Nat.add_le_add_left (ih nodup fun y hy hf => (List.mem_erase_of_ne (by rintro rfl; exact new hy)).2 (mem y (.tail _ hy) hf)) _

theorem sum_map_add {α : Type} (l : List α) (f g : α → Nat) : (l.map fun x => f x + g x).sum = (l.map f).sum + (l.map g).sum := by
  induction l with
  | nil => rfl
  | cons x l ih => simp only [List.map_cons, List.sum_cons, ih]; omega

theorem sum_map_le {α : Type} {l : List α} {f g : α → Nat} (h : ∀ x ∈ l, f x ≤ g x) : (l.map f).sum ≤ (l.map g).sum := by
  induction l with
  | nil => exact Nat.le_refl _
  | cons x l ih =>
    simp only [List.map_cons, List.sum_cons]
    exact Nat.add_le_add (h x (.head _)) (ih fun y hy => h y (.tail _ hy))

variable {d r a b t s : Nat}

/-! ## Weights -/

variable (d) in
/-- All qubits. -/
def cells : List Cell := datas d ++ checksX d ++ checksZ d

theorem mem_cells {q : Cell} : q ∈ cells d ↔ Data d q ∨ CheckX d q ∨ CheckZ d q := by
  simp only [cells, List.mem_append, mem_datas, mem_checksX, mem_checksZ, or_assoc]

theorem cells_nodup : (cells d).Nodup := by
  refine List.nodup_append.2 ⟨List.nodup_append.2 ⟨datas_nodup, checksX_nodup, fun q h q' h' e => ?_⟩, checksZ_nodup, fun q h q' h' e => ?_⟩
  · subst e; exact not_data_X (mem_checksX.1 h') (mem_datas.1 h)
  · subst e
    rcases List.mem_append.1 h with h | h
    · exact not_data_Z (mem_checksZ.1 h') (mem_datas.1 h)
    · exact not_Z_X (mem_checksX.1 h) (mem_checksZ.1 h')

variable (d) in
/-- The qubit at `q` is the control of a gate in step `s`. -/
def Leads (s : Nat) (q : Cell) : Prop := ∃ g ∈ gates d s, q = g.1
variable (d) in
/-- The qubit at `q` has a gate in step `s`. -/
def Busy (s : Nat) (q : Cell) : Prop := ∃ g ∈ gates d s, q = g.1 ∨ q = g.2

instance (q : Cell) : Decidable (Leads d s q) := by unfold Leads; infer_instance
instance (q : Cell) : Decidable (Busy d s q) := by unfold Busy; infer_instance

variable (d a) in
/-- The errors after step `s` that have an `X` here: 4 of the 15 errors of a gate on this qubit alone, or 2 of the 3 errors of a
qubit without a gate, which are 5 times as likely. -/
def after (s : Nat) (q : Cell) : Nat := if Busy d s q then 4 * a else 10 * a
variable (d a) in
/-- The 4 of the 15 errors of a gate with an `X` on both of its qubits are an `X` on the control before the gate. -/
def lead (s : Nat) (q : Cell) : Nat := if Leads d s q then 4 * a else 0
variable (d a) in
/-- The errors with an `X` before the first step of round `t`. -/
def fresh (t : Nat) (q : Cell) : Nat := if CheckZ d q then 15 * a else if Data d q then if t = 0 then 15 * a else 10 * a else 0
variable (d r a) in
/-- The errors with an `X` right before the measurements of round `t`. -/
def last (t : Nat) (q : Cell) : Nat := if CheckZ d q ∨ Data d q ∧ t + 1 = r then 15 * a else 0

variable (d r a) in
/-- **The errors with an `X` at `q` before step `s` of round `t`.** -/
def weight (t : Nat) : Nat → Cell → Nat
  | 0, q => fresh d a t q + lead d a 0 q
  | 1, q => after d a 0 q + lead d a 1 q
  | 2, q => after d a 1 q + lead d a 2 q
  | 3, q => after d a 2 q + lead d a 3 q
  | _, q => after d a 3 q + last d r a t q

variable (d r) in
/-- The part of the weights `w` that is on step `i` of the graph. -/
def bill (t s : Nat) (w : Cell → Nat) (i : Nat) : Nat := ((cells d).map fun q => hit (w q) (mark d r t s q) i).sum

theorem bill_add (w w' : Cell → Nat) (i : Nat) : bill d r t s (fun q => w q + w' q) i = bill d r t s w i + bill d r t s w' i := by
  simp only [bill, hit_add, sum_map_add]

theorem hit_le {w w' : Nat} (h : w ≤ w') (e : Option Nat) (i : Nat) : hit w e i ≤ hit w' e i := by unfold hit; split <;> omega

/-- A layer of noise on some of the qubits. -/
theorem le_bill {l : List Cell} (nodup : l.Nodup) {w w' : Cell → Nat} (le : ∀ q ∈ l, q ∈ cells d ∧ w' q ≤ w q) (i : Nat) :
    (l.map fun q => hit (w' q) (mark d r t s q) i).sum ≤ bill d r t s w i :=
  Nat.le_trans (sum_map_le fun q hq => hit_le (le q hq).2 _ _) (sum_le_of_mem nodup fun q hq _ => (le q hq).1)

/-! ## One step of a round -/

variable (d r a b) in
/-- `Follows` for the memory. -/
abbrev Told (ops : List Op) (F : Cell → Nat) (L : Nat → Nat) : Prop :=
  Follows d (15 * b) (memory d r a b).seen (signs d r) (memory d r a b).turns ops F L

variable {ops : List Op} {F : Cell → Nat} {L : Nat → Nat}

theorem told_step (odd : d % 2 = 1) (hd : 2 ≤ d) (ht : t < r) (hs : s < 4) (small : a ≤ b) (h : Told d r a b ops (flip d r t (s + 1)) L) :
    Told d r a b (step d a s ++ ops) (flip d r t s)
      fun i => bill d r t (s + 1) (after d a s) i + bill d r t s (lead d a s) i + L i := by
  have marks := does (t := t) (s := s + 1) odd hd ht
  have layer := (h.noise (l := idle d s) (faults := fun q => _) (w := fun q => hit (2 * (5 * a)) (mark d r t (s + 1) q)) fun q hq => by
    refine one_acts (p := 5 * a) ?_ (marks q) (by omega)
    have : q ∈ cells d := (List.mem_filter.1 hq).1
    rw [mem_cells] at this; unfold Data CheckX CheckZ at this; omega).noise (l := gates d s) (faults := fun g => _)
      (w := fun g i => hit (4 * a) (mark d r t (s + 1) g.1) i + hit (4 * a) (mark d r t (s + 1) g.2) i + hit (4 * a) (mark d r t s g.1) i)
      fun g hg => two_acts (gates_here g hg).1 (gates_here g hg).2 (marks g.1) (marks g.2)
        (by rw [← flip_on hs g hg]; exact does odd hd ht g.1) (by omega)
  have all := layer.gates gates_nodup gates_here gates_once gates_apart (flip_on hs) (flip_off (by omega) hs)
  refine (show Told d r a b (step d a s ++ ops) (flip d r t s) _ by
    rw [step, List.append_assoc, List.append_assoc]; exact all).mono fun i => ?_
  have inside : ∀ g ∈ gates d s, g.1 ∈ cells d ∧ g.2 ∈ cells d := fun g hg => by
    simp only [mem_cells]
    rcases mem_gates.1 hg with ⟨h₁, h₂, -⟩ | ⟨h₁, h₂, -⟩
    · exact ⟨.inr (.inl h₁), .inl h₂⟩
    · exact ⟨.inl h₂, .inr (.inr h₁)⟩
  have firsts : ((gates d s).map (·.1)).Nodup := nodup_map gates_nodup gates_once
  have seconds : ((gates d s).map (·.2)).Nodup := nodup_map gates_nodup gates_once'
  have idles : (idle d s).Nodup := cells_nodup.filter _
  have free {q : Cell} (h : q ∈ idle d s) : q ∈ cells d ∧ ¬ Busy d s q := by
    have h := List.mem_filter.1 h
    have no := of_decide_eq_true h.2
    exact ⟨h.1, fun ⟨g, hg, e⟩ => e.elim (no g hg).1 (no g hg).2⟩
  have different : ((gates d s).map (·.1) ++ ((gates d s).map (·.2) ++ idle d s)).Nodup := by
    refine List.nodup_append.2 ⟨firsts, List.nodup_append.2 ⟨seconds, idles, fun q h q' h' e => ?_⟩, fun q h q' h' e => ?_⟩
    · subst e
      obtain ⟨g, hg, rfl⟩ := List.mem_map.1 h
      exact (free h').2 ⟨g, hg, .inr rfl⟩
    · subst e
      obtain ⟨g, hg, rfl⟩ := List.mem_map.1 h
      rcases List.mem_append.1 h' with h' | h'
      · obtain ⟨g', hg', e⟩ := List.mem_map.1 h'
        exact gates_apart g' hg' g hg e
      · exact (free h').2 ⟨g, hg, .inl rfl⟩
  have later := le_bill (d := d) (r := r) (t := t) (s := s + 1) different (w := after d a s) (w' := after d a s) (fun q hq => ⟨by
    rcases List.mem_append.1 hq with h | h
    · obtain ⟨g, hg, rfl⟩ := List.mem_map.1 h; exact (inside g hg).1
    rcases List.mem_append.1 h with h | h
    · obtain ⟨g, hg, rfl⟩ := List.mem_map.1 h; exact (inside g hg).2
    · exact (free h).1, Nat.le_refl _⟩) i
  have before := le_bill (d := d) (r := r) (t := t) (s := s) firsts (w := lead d a s) (w' := lead d a s) (fun q hq => ⟨by
    obtain ⟨g, hg, rfl⟩ := List.mem_map.1 hq; exact (inside g hg).1, Nat.le_refl _⟩) i
  simp only [List.map_append, List.map_map, List.sum_append] at later before
  rw [sum_map_add, sum_map_add]
  have one := sum_map_le (l := gates d s) (f := fun g => hit (4 * a) (mark d r t (s + 1) g.1) i)
    (g := (fun q => hit (after d a s q) (mark d r t (s + 1) q) i) ∘ (·.1)) fun g hg => hit_le (by
      rw [after, if_pos ⟨g, hg, .inl rfl⟩]; exact Nat.le_refl _) _ _
  have two := sum_map_le (l := gates d s) (f := fun g => hit (4 * a) (mark d r t (s + 1) g.2) i)
    (g := (fun q => hit (after d a s q) (mark d r t (s + 1) q) i) ∘ (·.2)) fun g hg => hit_le (by
      rw [after, if_pos ⟨g, hg, .inr rfl⟩]; exact Nat.le_refl _) _ _
  have both := sum_map_le (l := gates d s) (f := fun g => hit (4 * a) (mark d r t s g.1) i)
    (g := (fun q => hit (lead d a s q) (mark d r t s q) i) ∘ (·.1)) fun g hg => hit_le (by
      rw [lead, if_pos ⟨g, hg, rfl⟩]; exact Nat.le_refl _) _ _
  have rest := sum_map_le (l := idle d s) (f := fun q => hit (2 * (5 * a)) (mark d r t (s + 1) q) i)
    (g := fun q => hit (after d a s q) (mark d r t (s + 1) q) i) fun q hq => hit_le (by
      rw [after, if_neg (free hq).2]; omega) _ _
  omega


/-! ## Between the rounds, at the start and at the end -/

private theorem right {q : Cell} (h : Data d q ∨ CheckZ d q ∨ CheckX d q) : q.1 ≤ 2 * d := (mem_board.1 (mem_board_of h)).1

/-- A layer of errors `Z` changes nothing. -/
theorem told_flipZ (small : a ≤ b) {l : List Cell} (h : Told d r a b ops F L) :
    Told d r a b (l.map (fun q => .flipZ (15 * a) (num d q)) ++ ops) F L :=
  (h.noise (l := l) (faults := fun q => _) (w := fun _ _ => 0) fun q _ => flipZ_acts (q := q) (p := 15 * a) (by omega)).mono fun i => by
    rw [show (l.map fun _ => 0).sum = 0 by induction l <;> simp_all, Nat.zero_add]; exact Nat.le_refl _

/-- A layer of errors `X` before step `s`. -/
theorem told_flipX (odd : d % 2 = 1) (hd : 2 ≤ d) (ht : t < r) (small : a ≤ b) {l : List Cell}
    (here : ∀ q ∈ l, q.1 ≤ 2 * d ∧ F q = flip d r t s q) (h : Told d r a b ops F L) :
    Told d r a b (l.map (fun q => .flipX (15 * a) (num d q)) ++ ops) F
      fun i => (l.map fun q => hit (15 * a) (mark d r t s q) i).sum + L i :=
  h.noise (l := l) (faults := fun q => _) (w := fun q => hit (15 * a) (mark d r t s q)) fun q hq =>
    flipX_acts (here q hq).1 ((here q hq).2 ▸ does odd hd ht q) (by omega)

/-- What an `X` flips after the last step of a round is what it flips before the first step of the next round, apart from the
checks `Z`, which are measured in between. -/
theorem flip_next {q : Cell} (h : ¬ CheckZ d q) : flip d r t 4 q = flip d r (t + 1) 0 q := by
  by_cases h₁ : Data d q
  · rcases data_or h₁ with m | m
    · rw [flip_A h₁ m, flip_A h₁ m]; rfl
    · rw [flip_B h₁ m, flip_B h₁ m]; rfl
  by_cases h₂ : CheckX d q
  · rw [(flip_X h₂).1, (flip_X h₂).2.2.2.2]
  · rw [flip_none h₁ h h₂, flip_none h₁ h h₂]

theorem told_between (odd : d % 2 = 1) (hd : 2 ≤ d) (ht : t + 1 < r) (small : a ≤ b) (h : Told d r a b ops (flip d r (t + 1) 0) L) :
    Told d r a b (between d a t ++ ops) (flip d r t 4)
      fun i => bill d r t 4 (last d r a t) i + bill d r (t + 1) 0 (fresh d a (t + 1)) i + L i := by
  have onZ {q : Cell} (hq : q ∈ checksZ d) : q.1 ≤ 2 * d := right (.inr (.inl (mem_checksZ.1 hq)))
  have onX {q : Cell} (hq : q ∈ checksX d) : q.1 ≤ 2 * d := right (.inr (.inr (mem_checksX.1 hq)))
  have data := h.noise (l := datas d) (faults := fun q => _) (w := fun q => hit (2 * (5 * a)) (mark d r (t + 1) 0 q)) fun q hq =>
    one_acts (p := 5 * a) (right (.inl (mem_datas.1 hq))) (does odd hd ht q) (by omega)
  have new := told_flipX (s := 0) odd hd ht small (l := checksZ d) (fun q hq => ⟨onZ hq, rfl⟩) data
  have results : Told d r a b ((checksZ d).flatMap (fun q => [.M (num d q) (result d t q), .R (num d q)]) ++ _) (flip d r t 4) _ :=
    new.each checksZ_nodup (fun q hq {ops G G'} e e' off now => by
      refine Follows.m (F := fun q' => if q' = q then 0 else G q') _ (onZ hq) ?_ (fun q' h => by rw [if_neg h, off q' h])
        (now.r (onZ hq) (if_pos rfl) fun q' h => if_neg h)
      rw [if_pos rfl, Nat.zero_xor, e', turns_Z odd (by omega) (mem_checksZ.1 hq), flip_Z (mem_checksZ.1 hq)])
      fun q hq => flip_next fun h => hq (mem_checksZ.2 h)
  have old := told_flipX (s := 4) odd hd (t := t) (by omega) small (l := checksZ d) (fun q hq => ⟨onZ hq, rfl⟩) results
  have turned : Told d r a b ((checksX d).flatMap (fun q => [.H (num d q), .M (num d q) (result d t q), .R (num d q), .H (num d q)]) ++ _) (flip d r t 4) _ :=
    (told_flipZ small (l := checksX d) old).each checksX_nodup (fun q hq {ops G G'} e e' off now => by
      have zero : flip d r t 4 q = 0 := (flip_X (mem_checksX.1 hq)).2.2.2.2
      have g := e.trans zero
      have g' := e'.trans zero
      have same (q' : Cell) : G' q' = G q' := by
        by_cases h : q' = q
        · rw [h, g, g']
        · exact off q' h
      refine Follows.congr (F := G) ?_ same
      refine .h (onX hq) g (.m _ (onX hq) ?_ (fun _ _ => rfl) (.r (onX hq) g (fun _ _ => rfl) (.h (onX hq) g now)))
      rw [turns_X odd (mem_checksX.1 hq), Nat.xor_zero]) fun _ _ => rfl
  refine (show Told d r a b (between d a t ++ ops) (flip d r t 4) _ by
    simp only [between, List.append_assoc]; exact told_flipZ small (l := checksX d) turned).mono fun i => ?_
  have before := le_bill (d := d) (r := r) (t := t) (s := 4) checksZ_nodup (w := last d r a t) (w' := fun _ => 15 * a) (fun q hq =>
    ⟨mem_cells.2 (.inr (.inr (mem_checksZ.1 hq))), by rw [last, if_pos (.inl (mem_checksZ.1 hq))]; exact Nat.le_refl _⟩) i
  have all : (datas d ++ checksZ d).Nodup := List.nodup_append.2 ⟨datas_nodup, checksZ_nodup, fun q h q' h' e => by
    subst e; exact not_data_Z (mem_checksZ.1 h') (mem_datas.1 h)⟩
  have later := le_bill (d := d) (r := r) (t := t + 1) (s := 0) all (w := fresh d a (t + 1)) (w' := fresh d a (t + 1)) (fun q hq =>
    ⟨mem_cells.2 ((List.mem_append.1 hq).elim (fun h => .inl (mem_datas.1 h)) fun h => .inr (.inr (mem_checksZ.1 h))), Nat.le_refl _⟩) i
  rw [List.map_append, List.sum_append] at later
  have one := sum_map_le (l := datas d) (f := fun q => hit (2 * (5 * a)) (mark d r (t + 1) 0 q) i)
    (g := fun q => hit (fresh d a (t + 1) q) (mark d r (t + 1) 0 q) i) fun q hq => hit_le (by
      have := mem_datas.1 hq
      rw [fresh, if_neg fun h => not_data_Z h this, if_pos this, if_neg (by omega)]; omega) _ _
  have two := sum_map_le (l := checksZ d) (f := fun q => hit (15 * a) (mark d r (t + 1) 0 q) i)
    (g := fun q => hit (fresh d a (t + 1) q) (mark d r (t + 1) 0 q) i) fun q hq => hit_le (by
      rw [fresh, if_pos (mem_checksZ.1 hq)]; exact Nat.le_refl _) _ _
  simp only [Nat.add_assoc] at *
  omega

theorem told_finish (odd : d % 2 = 1) (hd : 2 ≤ d) (ht : t + 1 = r) (small : a ≤ b) :
    Told d r a b (finish d a t) (flip d r t 4) (bill d r t 4 (last d r a t)) := by
  have onX {q : Cell} (hq : q ∈ checksX d) : q.1 ≤ 2 * d := right (.inr (.inr (mem_checksX.1 hq)))
  have cases {q : Cell} (hq : q ∈ checksZ d ++ datas d) : CheckZ d q ∨ Data d q :=
    (List.mem_append.1 hq).imp mem_checksZ.1 mem_datas.1
  have on {q : Cell} (hq : q ∈ checksZ d ++ datas d) : q.1 ≤ 2 * d := right ((cases hq).elim (fun h => .inr (.inl h)) .inl)
  have all : (checksZ d ++ datas d).Nodup := List.nodup_append.2 ⟨checksZ_nodup, datas_nodup, fun q h q' h' e => by
    subst e; exact not_data_Z (mem_checksZ.1 h) (mem_datas.1 h')⟩
  have nothing : Told d r a b [] (fun _ => 0) fun _ => 0 := .nil (memory d r a b).seen_views
  have results : Told d r a b ((checksZ d ++ datas d).flatMap (fun q => [.M (num d q) (result d t q)]) ++ []) (flip d r t 4) _ :=
    nothing.each all (fun q hq {ops G G'} e e' off now => by
      refine Follows.m _ (on hq) ?_ off now
      rw [e, e', Nat.zero_xor]
      rcases cases hq with h | h
      · rw [turns_Z odd (by omega) h, flip_Z h]
      · obtain rfl : t = r - 1 := by omega
        rw [turns_data odd (by omega) h])
      fun q hq => by
        have h₁ : ¬ Data d q := fun h => hq (List.mem_append.2 (.inr (mem_datas.2 h)))
        have h₂ : ¬ CheckZ d q := fun h => hq (List.mem_append.2 (.inl (mem_checksZ.2 h)))
        by_cases h₃ : CheckX d q
        · exact (flip_X h₃).2.2.2.2
        · exact flip_none h₁ h₂ h₃
  have old := told_flipX (s := 4) odd hd (t := t) (by omega) small (l := checksZ d ++ datas d) (fun q hq => ⟨on hq, rfl⟩) results
  have turned : Told d r a b ((checksX d).flatMap (fun q => [.H (num d q), .M (num d q) (result d t q), .H (num d q)]) ++ _) (flip d r t 4) _ :=
    old.each checksX_nodup (fun q hq {ops G G'} e e' off now => by
      have zero : flip d r t 4 q = 0 := (flip_X (mem_checksX.1 hq)).2.2.2.2
      have g := e.trans zero
      have g' := e'.trans zero
      have same (q' : Cell) : G' q' = G q' := by
        by_cases h : q' = q
        · rw [h, g, g']
        · exact off q' h
      refine Follows.congr (F := G) ?_ same
      refine .h (onX hq) g (.m _ (onX hq) ?_ (fun _ _ => rfl) (.h (onX hq) g now))
      rw [turns_X odd (mem_checksX.1 hq), Nat.xor_zero]) fun _ _ => rfl
  refine (show Told d r a b (finish d a t) (flip d r t 4) _ by
    have := told_flipZ small (l := checksX d) turned
    rw [← List.map_eq_flatMap, List.append_nil] at this
    exact this).mono fun i => ?_
  exact le_bill (d := d) (r := r) (t := t) (s := 4) all (w := last d r a t) (w' := fun _ => 15 * a) (fun q hq =>
    ⟨mem_cells.2 ((cases hq).elim (fun h => .inr (.inr h)) .inl), by
      rw [last, if_pos ((cases hq).imp id fun h => ⟨h, ht⟩)]; exact Nat.le_refl _⟩) i


/-! ## All rounds -/

variable (d) in
/-- The places of an `X` in the rounds from `t` on: a round, a step and a qubit. -/
def spots (t n : Nat) : List (Nat × Nat × Cell) :=
  (List.range' t n).flatMap fun t => (List.range 5).flatMap fun s => (cells d).map fun q => (t, s, q)

theorem mem_spots {t n : Nat} {x : Nat × Nat × Cell} : x ∈ spots d t n ↔ (t ≤ x.1 ∧ x.1 < t + n) ∧ x.2.1 < 5 ∧ x.2.2 ∈ cells d := by
  obtain ⟨t', s, q⟩ := x
  simp only [spots, List.mem_flatMap, List.mem_map, List.mem_range'_1, List.mem_range, Prod.mk.injEq]
  constructor
  · rintro ⟨_, h, _, h', _, h'', rfl, rfl, rfl⟩; exact ⟨h, h', h''⟩
  · rintro ⟨h, h', h''⟩; exact ⟨t', h, s, h', q, h'', rfl, rfl, rfl⟩

theorem spots_nodup (t n : Nat) : (spots d t n).Nodup := by
  refine nodup_flatMap List.nodup_range' (fun t _ => nodup_flatMap List.nodup_range (fun s _ => nodup_map cells_nodup fun q _ q' _ h => ?_)
    fun s _ s' _ x hx hx' => ?_) fun t _ t' _ x hx hx' => ?_
  · exact (Prod.mk.inj (Prod.mk.inj h).2).2
  · obtain ⟨_, _, rfl⟩ := List.mem_map.1 hx
    obtain ⟨_, _, h⟩ := List.mem_map.1 hx'
    exact (Prod.mk.inj (Prod.mk.inj h).2).1.symm
  · obtain ⟨_, _, hx⟩ := List.mem_flatMap.1 hx
    obtain ⟨_, _, rfl⟩ := List.mem_map.1 hx
    obtain ⟨_, _, hx'⟩ := List.mem_flatMap.1 hx'
    obtain ⟨_, _, h⟩ := List.mem_map.1 hx'
    exact (Prod.mk.inj h).1.symm

variable (d r a) in
/-- The part of all weights in the rounds from `t` on that is on step `i` of the graph. -/
def total (t n i : Nat) : Nat := ((spots d t n).map fun x => hit (weight d r a x.1 x.2.1 x.2.2) (mark d r x.1 x.2.1 x.2.2) i).sum

theorem total_succ (t n i : Nat) : total d r a t (n + 1) i =
    bill d r t 0 (weight d r a t 0) i + (bill d r t 1 (weight d r a t 1) i + (bill d r t 2 (weight d r a t 2) i +
      (bill d r t 3 (weight d r a t 3) i + (bill d r t 4 (weight d r a t 4) i + total d r a (t + 1) n i)))) := by
  have five : List.range 5 = [0, 1, 2, 3, 4] := rfl
  simp only [total, spots, List.range'_succ, List.flatMap_cons, List.map_append, List.sum_append, five, List.flatMap_nil, List.append_nil,
    List.map_map, Nat.add_assoc]
  rfl

/-- The steps of one round, before operations that begin with its measurements. -/
theorem told_round (odd : d % 2 = 1) (hd : 2 ≤ d) (ht : t < r) (small : a ≤ b) (h : Told d r a b ops (flip d r t 4) L) :
    Told d r a b (step d a 0 ++ (step d a 1 ++ (step d a 2 ++ (step d a 3 ++ ops)))) (flip d r t 0) fun i =>
      bill d r t 0 (lead d a 0) i + bill d r t 1 (weight d r a t 1) i + bill d r t 2 (weight d r a t 2) i + bill d r t 3 (weight d r a t 3) i +
        bill d r t 4 (after d a 3) i + L i := by
  have h₃ := told_step (s := 3) odd hd ht (by omega) small h
  have h₂ := told_step (s := 2) odd hd ht (by omega) small h₃
  have h₁ := told_step (s := 1) odd hd ht (by omega) small h₂
  refine (told_step (s := 0) odd hd ht (by omega) small h₁).mono fun i => ?_
  have w₁ : bill d r t 1 (weight d r a t 1) i = _ := bill_add (after d a 0) (lead d a 1) i
  have w₂ : bill d r t 2 (weight d r a t 2) i = _ := bill_add (after d a 1) (lead d a 2) i
  have w₃ : bill d r t 3 (weight d r a t 3) i = _ := bill_add (after d a 2) (lead d a 3) i
  rw [w₁, w₂, w₃]
  simp only [Nat.zero_add, show (1 : Nat) + 1 = 2 from rfl, show (2 : Nat) + 1 = 3 from rfl, show (3 : Nat) + 1 = 4 from rfl]
  omega

/-- The last rounds, from round `t` on. -/
theorem told_rounds (odd : d % 2 = 1) (hd : 2 ≤ d) (small : a ≤ b) (n : Nat) : ∀ t, t + n + 1 = r →
    ∃ L, Told d r a b (rounds d a t n) (flip d r t 0) L ∧ ∀ i, bill d r t 0 (fresh d a t) i + L i ≤ total d r a t (n + 1) i := by
  induction n with
  | zero =>
    intro t ht
    refine ⟨_, told_round odd hd (by omega) small (told_finish odd hd ht small), fun i => ?_⟩
    have w₀ : bill d r t 0 (weight d r a t 0) i = _ := bill_add (fresh d a t) (lead d a 0) i
    have w₄ : bill d r t 4 (weight d r a t 4) i = _ := bill_add (after d a 3) (last d r a t) i
    rw [total_succ, w₀, w₄]
    omega
  | succ n ih =>
    intro t ht
    obtain ⟨L, told, le⟩ := ih (t + 1) (by omega)
    refine ⟨_, told_round odd hd (by omega) small (told_between odd hd (by omega) small told), fun i => ?_⟩
    have w₀ : bill d r t 0 (weight d r a t 0) i = _ := bill_add (fresh d a t) (lead d a 0) i
    have w₄ : bill d r t 4 (weight d r a t 4) i = _ := bill_add (after d a 3) (last d r a t) i
    rw [total_succ, w₀, w₄]
    have := le i
    omega

/-- **All errors of the memory**, as steps of the graph with their weights. -/
theorem memory_follows (odd : d % 2 = 1) (hd : 2 ≤ d) (hr : 1 ≤ r) (small : a ≤ b) :
    ∃ F, Told d r a b (memory d r a b).ops F (total d r a 0 r) := by
  obtain ⟨L, told, le⟩ := told_rounds (r := r) odd hd small (r - 1) 0 (by omega)
  have onZ {q : Cell} (hq : q ∈ checksZ d) : q.1 ≤ 2 * d := right (.inr (.inl (mem_checksZ.1 hq)))
  have onX {q : Cell} (hq : q ∈ checksX d) : q.1 ≤ 2 * d := right (.inr (.inr (mem_checksX.1 hq)))
  have onD {q : Cell} (hq : q ∈ datas d) : q.1 ≤ 2 * d := right (.inl (mem_datas.1 hq))
  let F₁ : Cell → Nat := fun q => if CheckZ d q then 0 else flip d r 0 0 q
  let F₂ : Cell → Nat := fun q => if Data d q then 0 else F₁ q
  have z := told_flipX (s := 0) odd hd hr small (l := checksZ d) (fun q hq => ⟨onZ hq, rfl⟩) told
  have z' : Told d r a b ((checksZ d).flatMap (fun q => [.R (num d q)]) ++ _) F₁ _ :=
    z.each checksZ_nodup (fun q hq {ops G G'} e e' off now => now.r (onZ hq) (e'.trans (if_pos (mem_checksZ.1 hq))) off)
      fun q hq => if_neg fun h => hq (mem_checksZ.2 h)
  have x : Told d r a b ((checksX d).flatMap (fun q => [.R (num d q), .H (num d q)]) ++ _) F₁ _ :=
    (told_flipZ small (l := checksX d) z').each checksX_nodup (fun q hq {ops G G'} e e' off now => by
      have zero : F₁ q = 0 := by
        have := mem_checksX.1 hq
        show (if CheckZ d q then 0 else flip d r 0 0 q) = 0
        rw [if_neg (not_Z_X this)]; exact (flip_X this).1
      exact .r (onX hq) (e'.trans zero) off (.h (onX hq) (e.trans zero) now)) fun _ _ => rfl
  have y := told_flipX (s := 0) odd hd hr small (l := datas d) (fun q hq => ⟨onD hq, if_neg fun h => not_data_Z h (mem_datas.1 hq)⟩) x
  have y' : Told d r a b ((datas d).flatMap (fun q => [.R (num d q)]) ++ _) F₂ _ :=
    y.each datas_nodup (fun q hq {ops G G'} e e' off now => now.r (onD hq) (e'.trans (if_pos (mem_datas.1 hq))) off)
      fun q hq => if_neg fun h => hq (mem_datas.2 h)
  refine ⟨F₂, (show Told d r a b (memory d r a b).ops F₂ _ by
    rw [← List.map_eq_flatMap, ← List.map_eq_flatMap] at y'
    simp only [memory, start, List.append_assoc]
    exact y').mono fun i => ?_⟩
  have all : (datas d ++ checksZ d).Nodup := List.nodup_append.2 ⟨datas_nodup, checksZ_nodup, fun q h q' h' e => by
    subst e; exact not_data_Z (mem_checksZ.1 h') (mem_datas.1 h)⟩
  have first := le_bill (d := d) (r := r) (t := 0) (s := 0) all (w := fresh d a 0) (w' := fresh d a 0) (fun q hq =>
    ⟨mem_cells.2 ((List.mem_append.1 hq).elim (fun h => .inl (mem_datas.1 h)) fun h => .inr (.inr (mem_checksZ.1 h))), Nat.le_refl _⟩) i
  rw [List.map_append, List.sum_append] at first
  have one := sum_map_le (l := datas d) (f := fun q => hit (15 * a) (mark d r 0 0 q) i)
    (g := fun q => hit (fresh d a 0 q) (mark d r 0 0 q) i) fun q hq => hit_le (by
      have := mem_datas.1 hq
      rw [fresh, if_neg fun h => not_data_Z h this, if_pos this, if_pos rfl]; exact Nat.le_refl _) _ _
  have two := sum_map_le (l := checksZ d) (f := fun q => hit (15 * a) (mark d r 0 0 q) i)
    (g := fun q => hit (fresh d a 0 q) (mark d r 0 0 q) i) fun q hq => hit_le (by
      rw [fresh, if_pos (mem_checksZ.1 hq)]; exact Nat.le_refl _) _ _
  have := le i
  rw [show r - 1 + 1 = r by omega] at this
  omega

end LerProof.Memory
