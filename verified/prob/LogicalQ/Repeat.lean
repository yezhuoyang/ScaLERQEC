import LogicalQ.Hoare
/-!
# H-repeat

    { I } c { (−1)^e I }   gives   { I } repeat k { c } { (−1)^(e[0] ⊕ … ⊕ e[k − 1]) I }   for every k

where `e[r]` is the sum `e` of the results of round `r`.  `Triple.repeat` is this rule.  `Program.Meets.repeat` is the same for a program
with a specification: if it gives back what it gets, then all its rounds together meet the specification that `Program.repeated` writes
down, whatever the number of rounds is.  How the specification of one round was proved does not matter.
-/
namespace LogicalQ
variable {n : ℕ}

/-! ## The same commands at a later place -/

/-- The condition of a circuit that starts after `N` results: its result number `i` has the number `N + i`. -/
def Cond.later (N : ℕ) : Cond → Cond
  | sum m => sum (m * 2 ^ N)
  | back k => back k
  | not e => not (e.later N)
  | and e f => and (e.later N) (f.later N)
  | or e f => or (e.later N) (f.later N)
  | xor e f => xor (e.later N) (f.later N)
/-- `back` stays among the last `j` results. -/
def Cond.near : Cond → ℕ → Bool
  | sum _, _ => true
  | back k, j => k < j
  | not e, j => e.near j
  | and e f, j => e.near j && f.near j
  | or e f, j => e.near j && f.near j
  | xor e f, j => e.near j && f.near j

theorem value_later (m : ℕ) (s : Record) : ∀ u : Record, value (m * 2 ^ s.length) (u ++ s) = value m u
  | [] => by
    have := value_low (N := s.length) (m * 2 ^ s.length) (s := s) le_rfl
    rw [Nat.mul_mod_left, value_zero] at this
    exact this.symm
  | r :: u => by
    rw [List.cons_append, value, value, value_later m s u, List.length_append, Nat.testBit_mul_two_pow]; simp

theorem Cond.later_right {u : Record} (s : Record) (e : Cond) (h : e.near u.length = true) :
    (e.later s.length).at (u ++ s) = e.at u := by
  induction e with
  | sum m => exact value_later m s u
  | back k => simp only [near, decide_eq_true_eq] at h; simp [later, Cond.at, List.getElem?_append_left h]
  | not e ih => simp only [later, Cond.at, ih h]
  | _ => simp_all [near, later, Cond.at]

namespace Circuit

/-- The same circuit after `N` results -/
def later (N : ℕ) : Circuit n → Circuit n
  | seq c d => seq (c.later N) (d.later N)
  | ite e c d => ite (e.later N) (c.later N) (d.later N)
  | c => c
def near : Circuit n → ℕ → Bool
  | seq c d, j => c.near j && d.near (j + c.size)
  | ite e c d, j => e.near j && c.near j && d.near j
  | _, _ => true

theorem size_later (N : ℕ) (c : Circuit n) : (c.later N).size = c.size := by
  induction c <;> simp_all [later, size]

/-- What the circuit does after some results is what it does alone. -/
theorem later_right {s : Record} (c : Circuit n) : ∀ {u t K}, c.near u.length = true → Run (c.later s.length).prog (u ++ s) t K →
    ∃ v, t = v ++ s ∧ Run c.prog u v K := by
  induction c with
  | skip => rintro u _ _ _ ⟨⟩; exact ⟨u, rfl, .skip⟩
  | abort => rintro _ _ _ _ ⟨⟩
  | rot p => rintro u _ _ _ ⟨⟩; exact ⟨u, rfl, .rot⟩
  | meas p => intro u t K _ r; cases r with | meas v => exact ⟨v :: u, rfl, .meas v⟩
  | seq c d hc hd =>
    intro u t K h r; simp only [near, Bool.and_eq_true] at h
    cases r with | seq r q =>
    obtain ⟨v, rfl, r'⟩ := hc h.1 r
    obtain ⟨w, rfl, q'⟩ := hd (by rw [size_right c r']; exact h.2) q
    exact ⟨w, rfl, .seq r' q'⟩
  | ite e c d hc hd =>
    intro u t K h r; simp only [near, Bool.and_eq_true] at h
    simp only [later, prog, size_later] at r
    cases r with
    | yes x r => cases r with | seq r q =>
      obtain ⟨v, rfl, r'⟩ := hc h.1.2 r; obtain ⟨w, rfl, q'⟩ := own_pad _ q
      exact ⟨w, rfl, .yes (by rw [← x, e.later_right s h.1.1]) (.seq r' q')⟩
    | no x r => cases r with | seq r q =>
      obtain ⟨v, rfl, r'⟩ := hd h.2 r; obtain ⟨w, rfl, q'⟩ := own_pad _ q
      exact ⟨w, rfl, .no (by rw [← x, e.later_right s h.1.1]) (.seq r' q')⟩

/-- **`repeat k { c }`**: `k` rounds, one after the other.  Every round decides only by its own results. -/
def times (c : Circuit n) : ℕ → Circuit n
  | 0 => .skip
  | k + 1 => .seq (c.times k) (c.later (k * c.size))

theorem size_times (c : Circuit n) : ∀ k, (c.times k).size = k * c.size
  | 0 => by simp [times, size]
  | k + 1 => by rw [times, size, size_times c k, size_later, Nat.succ_mul]

/-- **What holds before the first round, and after a round if it holds before it, holds after every number of rounds.**  `u` are the
results of the first `k` rounds and `K` is what they do; `v` and `L` are the same for the next round, which starts without results. -/
theorem times_right {c : Circuit n} (near : c.near 0 = true) {I : ℕ → Record → Oper n → Prop} (zero : I 0 [] 1)
    (more : ∀ k u K v L, u.length = k * c.size → v.length = c.size → I k u K → Run c.prog [] v L → I (k + 1) (v ++ u) (L * K)) :
    ∀ {k t K}, Run (c.times k).prog [] t K → I k t K := by
  intro k; induction k with
  | zero => rintro _ _ ⟨⟩; exact zero
  | succ k ih =>
    intro t K r
    cases r with | seq r q =>
    rename_i u K L
    have l : u.length = k * c.size := by simpa [size_times] using size_right _ r
    rw [← l] at q
    obtain ⟨v, rfl, q'⟩ := later_right (u := []) c near q
    exact more k u K v L l (by simpa using size_right _ q') (ih r) q'
end Circuit

/-! ## The rule -/

/-- The sum `e` of every round, for `k` rounds with `N` results each -/
def rounds (N e : ℕ) : ℕ → ℕ
  | 0 => 0
  | k + 1 => rounds N e k ^^^ e * 2 ^ (k * N)

theorem rounds_low {N e : ℕ} (h : e < 2 ^ N) : ∀ k, rounds N e k < 2 ^ (k * N)
  | 0 => by simp [rounds]
  | k + 1 => by
    have two : (2 : ℕ) ^ ((k + 1) * N) = 2 ^ N * 2 ^ (k * N) := by rw [Nat.succ_mul, Nat.add_comm, pow_add]
    refine Nat.xor_lt_two_pow (lt_of_lt_of_le (rounds_low h k) (Nat.pow_le_pow_right two_pos (by rw [Nat.succ_mul]; omega))) ?_
    rw [two]; exact Nat.mul_lt_mul_of_pos_right h (by positivity)

theorem value_rounds {N e k : ℕ} (h : e < 2 ^ N) {u v : Record} (l : u.length = k * N) :
    value (rounds N e (k + 1)) (v ++ u) = (value (rounds N e k) u ^^ value e v) := by
  rw [rounds, value_xor, value_early (by rw [l]; exact rounds_low h k), ← l, value_later]

/-- **H-repeat**: what every round gives back, up to a sign, all rounds together give back.  The signs of the rounds are multiplied. -/
theorem Triple.repeat {I : Word n} {e : ℕ} {c : Circuit n} (near : c.near 0 = true) (low : e < 2 ^ c.size)
    (h : Triple 0 (.is I 0) c (.is I e)) (k : ℕ) : Triple 0 (.is I 0) (c.times k) (.is I (rounds c.size e k)) := by
  rw [word] at h ⊢
  intro s t K l r
  obtain rfl := List.length_eq_zero_iff.1 l
  refine Circuit.times_right near (I := fun k t K => (I.pauli.sg (value (rounds c.size e k) t)).op * K = K * (I.pauli.sg (value 0 [])).op)
    (by simp [rounds, value_zero]) ?_ r
  intro k u K v L lu _ one q
  have two := h [] v L rfl q
  simp only [value_rounds low lu, value_zero, Pauli.op_sg, Bool.false_eq_true, if_false, one_smul] at one two ⊢
  have two_signs : (if (value (rounds c.size e k) u ^^ value e v) = true then -1 else 1 : ℂ) =
      (if value (rounds c.size e k) u = true then -1 else 1) * (if value e v = true then -1 else 1) := by
    cases value (rounds c.size e k) u <;> cases value e v <;> simp
  rw [two_signs, mul_smul, smul_mul_assoc, ← mul_assoc, two, mul_assoc, ← mul_smul_comm, ← smul_mul_assoc, one, mul_assoc]

/-! ## Programs with a specification -/

/-- The bits of every round, one round after the other -/
def Port.times (N k : ℕ) (p : Port n) : Port n :=
  { p with bits := (List.range k).flatMap fun r => p.bits.map (·.later (r * N)) }
/-- **`repeat k { p }`**.  It gives back the qubits of the last round and the bits of all rounds: if `m` has 8 bits, then `m[8·r + i]` is
the bit `m[i]` of round `r`. -/
def Program.times (p : Program n) (k : ℕ) : Program n :=
  { p with circuit := p.circuit.times k, outputs := p.outputs.map (·.times p.circuit.size k) }

section Lines
variable (ports : List (Port n))

/-- `m[i]` of round `r` -/
def Place.round (r : ℕ) : Place → Place
  | all p => part p (r * (port ports p).bits.length)
  | part p i => part p (r * (port ports p).bits.length + i)
def Bit.round (r : ℕ) : Bit → Bit
  | const b => const b
  | is p => is (p.round ports r)
  | not e => not (e.round r)
  | and e f => and (e.round r) (f.round r)
  | or e f => or (e.round r) (f.round r)
  | xor e f => xor (e.round r) (f.round r)
  | eq e f => eq (e.round r) (f.round r)
  | ne e f => ne (e.round r) (f.round r)
namespace Term
/-- The same operator, with the results of round `r` -/
def round (r : ℕ) : Term → Term
  | neg t => neg (t.round r)
  | mul s t => mul (s.round r) (t.round r)
  | sign e => sign (e.round ports r)
  | t => t
/-- Only the signs, and only the rest -/
def signs : Term → Term
  | neg t => neg t.signs
  | mul s t => mul s.signs t.signs
  | sign e => sign e
  | _ => one
def bare : Term → Term
  | neg t => t.bare
  | mul s t => mul s.bare t.bare
  | sign _ => one
  | t => t
/-- There is no sign. -/
def clear : Term → Bool
  | neg _ | sign _ => false
  | mul s t => s.clear && t.clear
  | _ => true
/-- The operator with the signs of all `k` rounds -/
def all (t : Term) : ℕ → Term
  | 0 => t.bare
  | k + 1 => mul (t.signs.round ports k) (t.all k)
/-- The same product without parentheses, and without the factor 1 -/
def factors : Term → List Term
  | mul s t => s.factors ++ t.factors
  | neg t => neg one :: t.factors
  | one => []
  | t => [t]
def flat (t : Term) : Term := match t.factors with
  | [] => one
  | a :: l => l.foldl mul a
end Term

/-- **What `k` rounds promise, if one round promises `A ↦ B`.**  If `B` is only a sign, such as in `S[i](q) ↦ (−1)^m[i]`, then this is true
for every round, with its own results.  Otherwise `A` comes back, and the signs of all rounds are multiplied. -/
def repeated (k : ℕ) (f : Term × Term) : List (Term × Term) :=
  if f.2.bare.word ports = .one then (List.range k).map fun r => (f.1, f.2.round ports r)
  else if f.2.clear then [f] else [(f.1, (f.2.all ports k).flat)]
end Lines

/-! ### When this is right -/

/-- A sum of the results of the round, and nothing else -/
def Cond.low (N : ℕ) : Cond → Bool
  | sum m => m < 2 ^ N
  | back _ => false
  | not e => e.low N
  | and e f => e.low N && f.low N
  | or e f => e.low N && f.low N
  | xor e f => e.low N && f.low N
def Port.low (N : ℕ) (p : Port n) : Bool := p.bits.all (·.low N)
section
variable (ports : List (Port n))
/-- The bits are there. -/
def Bit.fits : Bit → Bool
  | const _ => true
  | is (.all p) => (port ports p).bits.length = 1
  | is (.part p i) => i < (port ports p).bits.length
  | not e => e.fits
  | and e f => e.fits && f.fits
  | or e f => e.fits && f.fits
  | xor e f => e.fits && f.fits
  | eq e f => e.fits && f.fits
  | ne e f => e.fits && f.fits
def Term.fits : Term → Bool
  | neg t => t.fits
  | mul s t => s.fits && t.fits
  | sign e => e.fits ports
  | _ => true
end
/-- A line of the specification that can be repeated: it is about the product `m` of checks of the input, or about an operator that comes
back. -/
def Program.again (p : Program n) (f : Term × Term) (m : ℕ) : Bool :=
  f.2.fits p.outputs &&
  if f.2.bare.word p.outputs = .one then
    f.1.plain p.inputs = .span (unsigned p.inputs) m || f.1.plain p.inputs = (Word.span (unsigned p.inputs) m).neg
  else f.1.plain p.inputs = f.2.bare.word p.outputs
/-- The program gives back what it gets, and every line can be repeated.  No check has a sign, and no bit goes in. -/
def Program.repeats (p : Program n) (spec : List (Term × Term)) (used : List ℕ) : Bool :=
  p.known = 0 && (signed p.inputs).isEmpty && (signed p.outputs).isEmpty &&
  p.circuit.near 0 && p.outputs.all (·.low p.circuit.size) && (unsigned p.outputs).all (fun s => (unsigned p.inputs).contains s) &&
  (unsigned p.inputs).all (fun s => (unsigned p.outputs).contains s) && spec.length = used.length &&
  (spec.zip used).all fun x => p.again x.1 x.2

/-! ### Why -/

theorem Cond.low_right {N : ℕ} {v : Record} (l : v.length = N) (w u : Record) (e : Cond) (h : e.low N = true) :
    (e.later u.length).at (w ++ (v ++ u)) = e.at v := by
  induction e with
  | sum m =>
    simp only [low, decide_eq_true_eq] at h
    simp only [later, Cond.at]
    rw [value_early, value_later]
    rw [List.length_append, l, pow_add]
    exact Nat.mul_lt_mul_of_pos_right h (by positivity)
  | back k => simp [low] at h
  | not e ih => simp only [later, Cond.at, ih h]
  | _ => simp_all [low, later, Cond.at]

theorem rounds_length {α β : Type*} (l : List α) (g : ℕ → α → β) : ∀ k, ((List.range k).flatMap fun r => l.map (g r)).length = k * l.length
  | 0 => by simp
  | k + 1 => by rw [List.range_succ, List.flatMap_append, List.length_append, rounds_length l g k]; simp [Nat.succ_mul]
/-- What stands at the place `r·m + i`, if every round has `m` values -/
theorem rounds_at {α β : Type*} (l : List α) (g : ℕ → α → β) {r i : ℕ} (hi : i < l.length) :
    ∀ {k}, r < k → ((List.range k).flatMap fun r => l.map (g r))[r * l.length + i]? = (l[i]?).map (g r)
  | 0, h => absurd h (by omega)
  | k + 1, h => by
    rw [List.range_succ, List.flatMap_append]
    rcases Nat.lt_or_ge r k with x | x
    · have : r * l.length + i < k * l.length := by
        have := Nat.mul_le_mul_right l.length (Nat.succ_le_of_lt x); rw [Nat.succ_mul] at this; omega
      rw [List.getElem?_append_left (by rw [rounds_length]; exact this)]
      exact rounds_at l g hi x
    · obtain rfl : r = k := by omega
      rw [List.getElem?_append_right (by rw [rounds_length]; omega), rounds_length]
      simp

theorem port_times (N k : ℕ) (ports : List (Port n)) (i : ℕ) : port (ports.map (·.times N k)) i = (port ports i).times N k := by
  simp only [port, List.getD_eq_getElem?_getD, List.getElem?_map]
  cases ports[i]? <;> simp [Port.times]
theorem qubits_times (N k : ℕ) (ports : List (Port n)) : Place.qubits (ports.map (·.times N k)) = Place.qubits ports := by
  funext q; cases q <;> rw [Place.qubits, port_times] <;> rfl
theorem port_low {N : ℕ} {ports : List (Port n)} (h : ports.all (·.low N) = true) (i : ℕ) : (port ports i).low N = true := by
  simp only [port, List.getD_eq_getElem?_getD]
  cases e : ports[i]? with
  | none => simp [Port.low]
  | some p => exact List.all_eq_true.1 h p (List.mem_of_getElem? e)
theorem unsigned_times (N k : ℕ) (ports : List (Port n)) : unsigned (ports.map (·.times N k)) = unsigned ports := by
  simp only [unsigned, List.flatMap_map]; rfl
theorem signed_times (N k : ℕ) (ports : List (Port n)) : signed (ports.map (·.times N k)) = signed ports := by
  simp only [signed, List.zipIdx_map, List.flatMap_map]; rfl

section
variable {N k r : ℕ} {ports : List (Port n)} (low : ports.all (·.low N) = true) (hr : r < k) {u v : Record} (lu : u.length = r * N)
  (lv : v.length = N) (w : Record)
include low hr lu lv

theorem bit_times {p i : ℕ} (h : i < (port ports p).bits.length) :
    (((port (ports.map (·.times N k)) p).bits[r * (port ports p).bits.length + i]?.toList).any (·.at (w ++ (v ++ u)))) =
      ((port ports p).bits[i]?.toList).any (·.at v) := by
  rw [port_times, Port.times]
  simp only
  rw [rounds_at _ (fun r e => Cond.later (r * N) e) h hr, List.getElem?_eq_getElem h]
  have := List.all_eq_true.1 (port_low low p) _ (List.getElem_mem h)
  simp only [Option.map_some, Option.toList_some, List.any_cons, List.any_nil, Bool.or_false]
  rw [← lu]; exact Cond.low_right lv w u _ this

theorem Bit.round_right (e : Bit) (h : e.fits ports = true) :
    (e.round ports r).at (ports.map (·.times N k)) (w ++ (v ++ u)) = e.at ports v := by
  induction e with
  | const b => rfl
  | is p =>
    cases p with
    | all p =>
      simp only [fits, decide_eq_true_eq] at h
      have := bit_times low hr lu lv w (p := p) (i := 0) (by omega)
      simp only [round, Place.round, Bit.at, Place.bits]
      rw [Nat.add_zero] at this
      rw [this]
      match e : (port ports p).bits, h with
      | [b], _ => rfl
    | part p i =>
      simp only [fits, decide_eq_true_eq] at h
      exact bit_times low hr lu lv w h
  | not e ih => simp only [round, Bit.at, ih h]
  | _ => simp_all [fits, round, Bit.at]

theorem Term.round_right (a : Term) (h : a.fits ports = true) :
    (a.round ports r).op (ports.map (·.times N k)) (w ++ (v ++ u)) = a.op ports v := by
  induction a with
  | sign e => simp only [round, Term.op, Bit.round_right low hr lu lv w e h]
  | neg s ih => simp only [round, Term.op, ih h]
  | mul s t hs ht =>
    simp only [fits, Bool.and_eq_true] at h
    simp only [round, Term.op, hs h.1, ht h.2]
  | on letters places =>
    simp only [round, Term.op, qubits_times]
  | _ => simp only [round, Term.op, port_times] <;> rfl
end

section
variable {ports : List (Port n)}
theorem Term.bare_right (t : Record) (a : Term) : a.bare.op ports t = (a.bare.word ports).pauli.op := by
  have none : (a.bare.cond ports).at t = false := by
    induction a with
    | mul s t hs ht => simp only [bare, cond, Cond.at, hs, ht, Bool.xor_false]
    | neg s h => exact h
    | _ => simp [bare, cond, Cond.at, value_zero]
  rw [word_right, none]; rfl
theorem Term.signs_right (t : Record) (a : Term) :
    ∃ c : ℂ, a.signs.op ports t = c • 1 ∧ a.op ports t = c • a.bare.op ports t := by
  induction a with
  | neg s h => obtain ⟨c, x, y⟩ := h; exact ⟨-c, by simp only [signs, op, x]; module, by simp only [bare, op, y]; module⟩
  | mul r s hr hs =>
    obtain ⟨c, x, y⟩ := hr; obtain ⟨d, x', y'⟩ := hs
    exact ⟨c * d, by simp only [signs, op, x, x', smul_mul_smul_comm, mul_one], by simp only [bare, op, y, y', smul_mul_smul_comm]⟩
  | sign e => refine ⟨if e.at ports t then -1 else 1, ?_, ?_⟩ <;> simp only [signs, bare, op] <;> split <;> module
  | _ => exact ⟨1, by simp only [signs, op, one_smul], by simp only [bare, one_smul]⟩
theorem Term.flat_right (t : Record) (a : Term) : a.flat.op ports t = a.op ports t := by
  have all : (a.factors.map (·.op ports t)).prod = a.op ports t := by
    induction a with
    | mul r s hr hs => rw [factors, List.map_append, List.prod_append, hr, hs, op]
    | neg s h => rw [factors, List.map_cons, List.prod_cons, h, op, op, op]; exact neg_one_mul (s.op ports t)
    | one => rfl
    | _ => simp only [factors, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one]
  have fold : ∀ (l : List Term) (b : Term), (l.foldl mul b).op ports t = b.op ports t * (l.map (·.op ports t)).prod := by
    intro l; induction l with
    | nil => intro b; simp
    | cons c l h => intro b; rw [List.foldl_cons, h, op, List.map_cons, List.prod_cons, mul_assoc]
  rw [← all, flat]; split
  · rename_i e; rw [e]; rfl
  · rename_i e; rw [e, fold, List.map_cons, List.prod_cons]
theorem Term.clear_right (t : Record) (a : Term) (h : a.clear = true) : a.op ports t = a.bare.op ports t := by
  induction a with
  | neg s => simp [clear] at h
  | sign e => simp [clear] at h
  | mul r s hr hs => simp only [clear, Bool.and_eq_true] at h; simp only [op, bare, hr h.1, hs h.2]
  | _ => rfl
theorem Term.fits_signs {a : Term} (h : a.fits ports = true) : a.signs.fits ports = true := by
  induction a with
  | mul r s hr hs => simp only [fits, Bool.and_eq_true] at h; simp only [signs, fits, hr h.1, hs h.2, Bool.and_self]
  | neg s ih => exact ih h
  | sign e => exact h
  | _ => rfl
theorem word_times (N k : ℕ) (a : Term) : a.word (ports.map (·.times N k)) = a.word ports := by
  induction a with
  | on letters places =>
    simp only [Term.word, qubits_times]
  | neg s h => simp only [Term.word, h]
  | mul s t hs ht => simp only [Term.word, hs, ht]
  | _ => simp only [Term.word, port_times] <;> rfl
/-- The signs of some rounds and the operator -/
theorem Term.all_right (N K : ℕ) (T : Record) (a : Term) : ∀ k, ∃ c : ℂ,
    (a.all ports k).op (ports.map (·.times N K)) T = c • (a.bare.word ports).pauli.op
  | 0 => ⟨1, by rw [all, bare_right, word_times, one_smul]⟩
  | k + 1 => by
    obtain ⟨c, h⟩ := all_right N K T a k
    have one : ∃ d : ℂ, (a.signs.round ports k).op (ports.map (·.times N K)) T = d • 1 := by
      clear h
      induction a with
      | neg s h => obtain ⟨d, h⟩ := h; exact ⟨-d, by simp only [signs, round, op, h]; module⟩
      | mul r s hr hs =>
        obtain ⟨d, h⟩ := hr; obtain ⟨d', h'⟩ := hs
        exact ⟨d * d', by simp only [signs, round, op, h, h', smul_mul_smul_comm, mul_one]⟩
      | sign e =>
        refine ⟨if (e.round ports k).at (ports.map (·.times N K)) T then -1 else 1, ?_⟩
        simp only [signs, round, op]
        cases (e.round ports k).at (ports.map (·.times N K)) T <;> simp only [if_true, Bool.false_eq_true, if_false] <;> module
      | _ => exact ⟨1, by rw [one_smul]; rfl⟩
    obtain ⟨d, x⟩ := one
    exact ⟨d * c, by rw [all, op, x, h, smul_mul_smul_comm, one_mul]⟩
/-- Without signs, all rounds together have none. -/
theorem Term.all_clear {ports' : List (Port n)} (T : Record) (a : Term) (h : a.clear = true) :
    ∀ k, (a.all ports k).op ports' T = a.bare.op ports' T
  | 0 => rfl
  | k + 1 => by
    have one : (a.signs.round ports k).op ports' T = 1 := by
      induction a with
      | neg s => simp [clear] at h
      | sign e => simp [clear] at h
      | mul r s hr hs => simp only [clear, Bool.and_eq_true] at h; simp only [signs, round, op, hr h.1, hs h.2, one_mul]
      | _ => rfl
    rw [all, op, one, one_mul, all_clear T a h k]
end

/-- **H-repeat for programs.**  If a program meets its specification and gives back what it gets, then for every `k`, `k` rounds of it meet
`repeated k`, which are the same lines for all rounds. -/
theorem Program.Meets.repeat {p : Program n} {spec : List (Term × Term)} (h : p.Meets spec) (used : List ℕ)
    (ok : p.repeats spec used = true) (k : ℕ) : (p.times k).Meets (spec.flatMap (repeated p.outputs k)) := by
  simp only [repeats, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, List.contains_iff_mem, List.isEmpty_iff] at ok
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨known, noneIn⟩, noneOut⟩, near⟩, low⟩, there⟩, back⟩, len⟩, lines⟩ := ok
  have low : p.outputs.all (·.low p.circuit.size) = true := List.all_eq_true.2 low
  have line : ∀ f ∈ spec, ∃ m, p.again f m = true := by
    intro f hf
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hf
    have : (spec[i], used[i]'(by omega)) ∈ spec.zip used := List.mem_iff_getElem.2 ⟨i, by simp; omega, by simp⟩
    exact ⟨_, lines _ this⟩
  intro r₀ zero ψ start t K r
  obtain rfl : r₀ = [] := List.eq_nil_of_length_eq_zero (zero.trans known)
  have hψ : ∀ s ∈ unsigned p.inputs, s.pauli.op ψ = ψ := ((checks_iff _ _ _).1 start).1
  have checks_in : ∀ φ : State n, (∀ s ∈ unsigned p.inputs, s.pauli.op φ = φ) → ∀ s ∈ checks p.inputs, s.op p.inputs [] φ = φ := fun φ g =>
    (checks_iff _ _ _).2 ⟨g, by simp [noneIn]⟩
  -- `t` are the results of the first `j` rounds, and `K` is what they do.  Whatever is measured later (`w`) changes nothing.
  have all := Circuit.times_right near (I := fun j t K => j ≤ k → (∀ s ∈ unsigned p.inputs, s.pauli.op (K ψ) = K ψ) ∧
      ∀ f ∈ spec, ∀ w, if f.2.bare.word p.outputs = .one
        then ∀ r < j, (f.2.round p.outputs r).op (p.times k).outputs (w ++ t) (K ψ) = K (f.1.op p.inputs [] ψ)
        else (f.2.all p.outputs j).op (p.times k).outputs (w ++ t) (K ψ) = K (f.1.op p.inputs [] ψ))
    (by
      refine fun _ => ⟨by simpa using hψ, fun f hf w => ?_⟩
      obtain ⟨m, a⟩ := line f hf
      simp only [again, Bool.and_eq_true] at a
      split
      · simp
      · rename_i x; rw [if_neg x, decide_eq_true_eq] at a
        simp only [Term.all, Program.times, Module.End.one_apply]
        rw [Term.bare_right, word_times, Term.plain_right, a.2])
    (by
      intro j t K v L lt lv ih r hj
      obtain ⟨good, old⟩ := ih (by omega)
      obtain ⟨out, new⟩ := h [] known.symm (K ψ) (checks_in _ good) v L r
      have out := ((checks_iff _ _ _).1 out).1
      refine ⟨fun s hs => out s (back s hs), fun f hf w => ?_⟩
      obtain ⟨m, a⟩ := line f hf
      simp only [again, Bool.and_eq_true] at a
      have fits := a.1
      have now := new f hf
      have before := old f hf (w ++ v)
      rw [List.append_assoc] at before
      split
      · rename_i x; rw [if_pos x] at a before
        intro i hi
        obtain ⟨c, value⟩ : ∃ c : ℂ, ∀ φ : State n, (∀ s ∈ unsigned p.inputs, s.pauli.op φ = φ) → f.1.op p.inputs [] φ = c • φ := by
          simp only [Bool.or_eq_true, decide_eq_true_eq] at a
          rcases a.2 with e | e
          · exact ⟨1, fun φ g => by rw [Term.plain_right, e, span_one g, one_smul]⟩
          · exact ⟨-1, fun φ g => by rw [Term.plain_right, e, Word.pauli_neg, op_neg, LinearMap.neg_apply, span_one g, neg_smul, one_smul]⟩
        rcases Nat.lt_succ_iff_lt_or_eq.1 hi with y | rfl
        · have := congrArg L (before i y)
          obtain ⟨d, -, e⟩ := Term.signs_right (ports := (p.times k).outputs) (w ++ (v ++ t)) (f.2.round p.outputs i)
          have one : (f.2.round p.outputs i).bare.op (p.times k).outputs (w ++ (v ++ t)) = 1 := by
            have same : ∀ a : Term, (a.round p.outputs i).bare = a.bare := by
              intro a; induction a with
              | mul s t hs ht => simp only [Term.round, Term.bare, hs, ht]
              | neg s h => exact h
              | _ => rfl
            rw [Term.bare_right, same, Program.times, word_times, x, Word.pauli_one, op_one]
          rw [e, one] at this ⊢
          simpa using this
        · rw [Program.times, Term.round_right low hj lt lv w f.2 fits, Module.End.mul_apply, now, value _ good, value _ hψ]
          simp
      · rename_i x; rw [if_neg x] at a before
        rw [decide_eq_true_eq] at a
        obtain ⟨c, all⟩ := Term.all_right (ports := p.outputs) p.circuit.size k (w ++ (v ++ t)) f.2 j
        obtain ⟨d, x, y⟩ := Term.signs_right (ports := p.outputs) v f.2
        rw [Program.times] at before ⊢
        rw [Term.all, Term.op, Term.round_right low hj lt lv w _ (Term.fits_signs fits), x, all]
        rw [all] at before
        rw [y, Term.bare_right, Term.plain_right, a.2] at now
        rw [Term.plain_right, a.2] at before ⊢
        simp only [LinearMap.smul_apply, Module.End.mul_apply, Module.End.one_apply] at now before ⊢
        rw [← before, map_smul, ← now, smul_comm])
    r
  obtain ⟨good, lines⟩ := all le_rfl
  refine ⟨?_, ?_⟩
  · refine (checks_iff _ _ _).2 ⟨?_, by simp [Program.times, signed_times, noneOut]⟩
    rw [Program.times, unsigned_times]; exact fun s hs => good s (there s hs)
  · intro g hg
    obtain ⟨f, hf, hg⟩ := List.mem_flatMap.1 hg
    have := lines f hf []
    rw [List.nil_append] at this
    unfold repeated at hg
    split at hg
    · rename_i x; rw [if_pos x] at this
      obtain ⟨i, hi, rfl⟩ := List.mem_map.1 hg
      exact this i (List.mem_range.1 hi)
    · rename_i x; rw [if_neg x] at this
      split at hg
      · rename_i y; obtain rfl := List.mem_singleton.1 hg
        rwa [Term.all_clear _ _ y, ← Term.clear_right _ _ y] at this
      · obtain rfl := List.mem_singleton.1 hg; rwa [Term.flat_right]
end LogicalQ
