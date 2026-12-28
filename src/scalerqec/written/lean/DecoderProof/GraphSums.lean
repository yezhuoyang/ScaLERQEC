import DecoderProof.Formula
/-!
# Sums over the graph, for invariants

What a decoder does to its correction is almost always one step: one bit changes.  Then one term of a sum changes (`xorAll_change`).
`explained` turns two sums into `∃ C, ∂C = s ∧ c = L(C)`: they say that the bits of `x` have the syndrome, and give the answer.
-/
namespace DecoderProof.IR.Named

/-! ## Sums in general -/

section
variable {l : List Nat} {f g : Nat → Nat}

@[simp] theorem xorAll_nil : xorAll [] f = 0 := rfl
@[simp] theorem xorAll_cons {d : Nat} : xorAll (d :: l) f = f d ^^^ xorAll l f := rfl
@[simp] theorem sumAll_nil : sumAll [] f = 0 := rfl
@[simp] theorem sumAll_cons {d : Nat} : sumAll (d :: l) f = f d + sumAll l f := rfl

theorem xorAll_congr (h : ∀ d ∈ l, f d = g d) : xorAll l f = xorAll l g := by
  induction l with
  | nil => rfl
  | cons d l ih => rw [xorAll_cons, xorAll_cons, h d (.head _), ih fun e i => h e (.tail _ i)]

theorem xorAll_zero (h : ∀ d ∈ l, f d = 0) : xorAll l f = 0 := by
  induction l with
  | nil => rfl
  | cons d l ih => rw [xorAll_cons, h d (.head _), ih fun e i => h e (.tail _ i)]; rfl

/-- One term changes, so the sum changes by the difference. -/
theorem xorAll_change (nodup : l.Nodup) {e : Nat} (h : ∀ d ∈ l, d ≠ e → g d = f d) :
    xorAll l g = xorAll l f ^^^ if e ∈ l then f e ^^^ g e else 0 := by
  induction l with
  | nil => simp
  | cons d l ih =>
    have ⟨out, nodup⟩ := List.nodup_cons.1 nodup
    rw [xorAll_cons, xorAll_cons]
    by_cases i : d = e
    · subst i
      rw [xorAll_congr fun a m => h a (.tail _ m) fun i => out (i ▸ m), if_pos (.head _)]
      ac_nf; rw [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]
    · rw [ih nodup fun a m => h a (.tail _ m), h d (.head _) i, Nat.xor_assoc]
      simp [show e ≠ d from fun j => i j.symm]

theorem xorAll_one (nodup : l.Nodup) {e a : Nat} : xorAll l (fun d => if d = e then a else 0) = if e ∈ l then a else 0 := by
  rw [xorAll_change nodup (f := fun _ => 0) (e := e) fun d _ i => if_neg i, xorAll_zero fun _ _ => rfl]
  simp

end

@[simp] theorem mem_between {a b d : Nat} : d ∈ between a b ↔ a ≤ d ∧ d < b := by
  simp only [between, List.mem_map, List.mem_range]
  exact ⟨fun ⟨i, l, e⟩ => by omega, fun h => ⟨d - a, by omega, by omega⟩⟩

theorem nodup_between (a b : Nat) : (between a b).Nodup :=
  List.pairwise_map.2 (List.nodup_range.imp fun n h => n (Nat.add_left_cancel h))

theorem between_zero (n : Nat) : between 0 n = List.range n := by simp [between]

/-! ## Conditions -/

theorem ltu_ne {B : Board} {σ : State} {a b : Val} : (Val.op .ltu a b).val B σ ≠ 0 ↔ a.val B σ < b.val B σ := by
  simp only [Val.val, Op.eval]; split <;> simp [*]
theorem ltu_eq {B : Board} {σ : State} {a b : Val} : (Val.op .ltu a b).val B σ = 0 ↔ b.val B σ ≤ a.val B σ := by
  simp only [Val.val, Op.eval]; split <;> simp <;> omega

/-! ## Sums over a graph -/

namespace Board

/-- What is true for the graph of every circuit, and what the kernel checks for each: every end is a detector, and no edge has an end twice. -/
class Good (B : Board) : Prop where
  inside : ∀ g ∈ B.graph, ∀ d ∈ g.D, d < B.detectors
  once : ∀ g ∈ B.graph, g.D.Nodup

variable {B : Board}

theorem nodup_near (v : Nat) : (B.near v).Nodup := List.Pairwise.filter _ List.nodup_range

@[simp] theorem mem_near {v e : Nat} : e ∈ B.near v ↔ e < B.graph.length ∧ v ∈ B.ends e := by
  simp [near]

theorem Good.nodup_ends (good : B.Good) (e : Nat) : (B.ends e).Nodup := by
  unfold ends
  cases h : B.graph[e]? with
  | none => exact List.nodup_nil
  | some g => exact good.once g (List.mem_of_getElem? h)

theorem Good.ends_lt (good : B.Good) {e d : Nat} (h : d ∈ B.ends e) : d < B.detectors := by
  unfold ends at h
  cases g : B.graph[e]? with
  | none => simp [g] at h
  | some g' => rw [g] at h; exact good.inside g' (List.mem_of_getElem? g) d h

end Board

theorem observables_sum : ∀ (G : Graph) (x : Choice),
    G.observables x = xorAll (List.range G.length) fun e => (x e).toNat * ((G[e]?.map Edge.obs).getD 0) := by
  intro G
  induction G with
  | nil => exact fun _ => rfl
  | cons g G ih =>
    intro x
    rw [Graph.observables, ih, List.length_cons, List.range_succ_eq_map, xorAll_cons]
    congr 1
    · cases x 0 <;> simp
    · unfold xorAll; rw [List.foldr_map]; rfl

private theorem flips_bit {D : List Nat} (nodup : D.Nodup) (v : Nat) : (DecoderProof.flips D).testBit v = decide (v ∈ D) := by
  induction D with
  | nil => simp [DecoderProof.flips]
  | cons d D ih =>
    have ⟨out, nodup⟩ := List.nodup_cons.1 nodup
    rw [DecoderProof.flips, Nat.testBit_xor, ih nodup, Nat.testBit_two_pow]
    by_cases i : d = v
    · subst i; simp [out]
    · simp [i, show v ≠ d from fun j => i j.symm]

theorem syndrome_sum {v : Nat} : ∀ (G : Graph) (x : Choice), (∀ g ∈ G, g.D.Nodup) →
    ((G.syndrome x).testBit v).toNat = xorAll (List.range G.length) fun e => (x e && ((G[e]?.map Edge.D).getD []).contains v).toNat := by
  intro G
  induction G with
  | nil => intro x _; simp [Graph.syndrome, xorAll]
  | cons g G ih =>
    intro x once
    rw [Graph.syndrome, List.length_cons, List.range_succ_eq_map, xorAll_cons]
    have : xorAll ((List.range G.length).map Nat.succ) (fun e => (x e && (((g :: G)[e]?.map Edge.D).getD []).contains v).toNat) =
        ((Graph.syndrome G fun i => x (i + 1)).testBit v).toNat := by
      rw [ih _ fun k i => once k (.tail _ i)]; unfold xorAll; rw [List.foldr_map]; rfl
    rw [this, Nat.testBit_xor]
    have : (if x 0 then g.dets else 0).testBit v = (x 0 && (((g :: G)[0]?.map Edge.D).getD []).contains v) := by
      cases x 0 with
      | false => simp
      | true => simp [Edge.dets, flips_bit (once g (.head _))]
    rw [this]
    generalize (x 0 && _) = a, (Nat.testBit _ v) = b
    cases a <;> cases b <;> rfl

theorem xorAll_filter {l : List Nat} {p : Nat → Bool} {f : Nat → Nat} : xorAll (l.filter p) f = xorAll l fun d => if p d then f d else 0 := by
  induction l with
  | nil => rfl
  | cons d l ih =>
    rw [List.filter_cons]
    split <;> rename_i h <;> simp [h, ih]

/-- A bit of the syndrome is the sum of the bits of the edges at this detector. -/
theorem Board.Good.syndrome {B : Board} (good : B.Good) (x : Choice) (v : Nat) :
    ((B.graph.syndrome x).testBit v).toNat = xorAll (B.near v) fun e => (x e).toNat := by
  rw [syndrome_sum _ _ good.once, near, xorAll_filter]
  refine xorAll_congr fun e _ => ?_
  show (x e && (B.ends e).contains v).toNat = _
  cases x e <;> cases (B.ends e).contains v <;> rfl

/-- **`∃ C, ∂C = s ∧ c = L(C)`, from the sums that an invariant can have.** -/
theorem Board.Good.explained {B : Board} (good : B.Good) {s out : Nat} {x : Choice} (small : s < 2 ^ B.detectors)
    (left : ∀ v < B.detectors, xorAll (B.near v) (fun e => (x e).toNat) = (s.testBit v).toNat)
    (answer : out = xorAll (between 0 B.graph.length) fun e => (x e).toNat * B.flips e) :
    ∃ x, B.graph.syndrome x = s ∧ B.graph.observables x = out := by
  refine ⟨x, Nat.eq_of_testBit_eq fun v => ?_, ?_⟩
  · have bit := good.syndrome x v
    by_cases h : v < B.detectors
    · rw [left v h] at bit
      revert bit
      cases (B.graph.syndrome x).testBit v <;> cases s.testBit v <;> simp
    · have : B.near v = [] := by
        refine List.eq_nil_iff_forall_not_mem.2 fun e i => h (good.ends_lt (mem_near.1 i).2)
      rw [this] at bit
      rw [Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le small (Nat.pow_le_pow_right (by decide) (Nat.not_lt.1 h)))]
      revert bit
      cases (B.graph.syndrome x).testBit v <;> simp
  · rw [answer, between_zero, observables_sum]; rfl

end DecoderProof.IR.Named
