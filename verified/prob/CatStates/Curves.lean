import CatStates.Rates
import LogicalQ.CurveCalls
/-!
# The logical error rate for every `p`

`Rates.lean` has one sum for each value of `p`.  Here the kernel finds the numbers `N₂, N₃, …` in `N₂·(p/15)²·(1 − p)ⁿ⁻² + N₃·(p/15)³·(1 − p)ⁿ⁻³ + …` once, and each way through the program is one line about
all `p ≤ 1/2`.
-/
set_option maxRecDepth 1000000
set_option linter.dupNamespace false
namespace LogicalQ.Noise.CatStates
open ScalerCore ScalerCore.Clifford
open LerProof (Factors.Test)
open Signs

/-- The table with the last bit about the final state -/
theorem split_rows (k : ℕ) (rows : Shares) : split k (after (6 * k + 6) rows 1 2) = asCircuit (15 * 2) (6 * k + 6) 1 rows := by
  have e : ((List.range (6 * k + 6)).map ([·]) ++ [[6 * k + 6]] : List (List ℕ)).take (6 * k + 6) = (List.range (6 * k + 6)).map ([·]) := by
    rw [List.take_append_of_le_length (by simp), List.take_of_length_le (by simp)]
  have e' : ((List.range (6 * k + 6)).map ([·]) ++ [[6 * k + 6]] : List (List ℕ)).drop (6 * k + 6) = [[6 * k + 6]] := by
    rw [List.drop_append_of_le_length (by simp), List.drop_of_length_le (by simp)]; rfl
  simp only [split, after, asCircuit, e, e', members, mul_one]
  rfl

/-- **The probability of one way through the program together with the event, for every `p ≤ 1/2`**: the table is compared with the program once. -/
theorem way_every {D : ℕ → Option ℕ} (hD : Answers D) {o : Outs} {K : List (List Factors.Test × Bool)} {k n : ℕ} (hk : k ≤ 4) (hn : 3 ≤ n) {c : Straight} (T : Checked k n c) {rows : Shares}
    (table : isTableZ k n c 1 2 (after (6 * k + 6) rows 1 2) = true) (small : ∀ r ∈ rows, ∀ a ∈ r, a.1 < 2 ^ (6 * k + 7)) {w tests : List Factors.Test} (h : isWay o K k w tests = true)
    {V : Values} (hV : data.Fits V) (h0 : 0 ≤ V.number "p") (h1 : V.number "p" ≤ 1 / 2) {x : Bool} {ψ : Clifford.State} (hψ : (besideZ n x).start.Of n ψ) :
    (Deciding.ends c).chance gates V (List.range n) n (besideZ n x).start ψ operators (fun r v => Plan.decided (sums 4) K r = true ∧ fails D x (o.at r) v) =
      meanOf rows (V.number "p" / 15) (fun v => if tests.all (·.at_ v) then 1 else 0) 0 := by
  have bits := (lengths k hk).1
  have F : c.Fits (besideZ n x) data before 1 [x] operators (ending k) [("p", 1, 1, 1)] 15 15 1 2 (15 * 2) (asCircuit (15 * 2) (ending k).bits.length (ending k).parts.length rows) :=
    ⟨rfl, T.noise, by rw [bits, show (ending k).parts.length = 1 from rfl, ← split_rows]; exact (Asked.sameAs_signs ..).trans table, T.known, T.right⟩
  have inside : within (6 * k + 7) tests = true := by simp only [isWay, Bool.and_eq_true] at h; exact h.1.2
  have size : (ending k).bits.length + (ending k).parts.length = 6 * k + 7 := by rw [bits]; rfl
  refine F.every (by rw [size]; exact small) rfl ?_ hV ?_ h0 (by exact_mod_cast h1) (by rw [size]; exact inside) (fun r hr v => way_right hD hk h r ?_ v) hψ
  · intro P hP q hq
    have : ∀ P ∈ operators, ∀ a ∈ P, a.qubit < 3 := by decide
    exact (this P hP q hq).trans_le hn
  · intro y hy
    obtain rfl := List.mem_singleton.1 hy
    refine ⟨one_pos, ?_⟩
    show V.number "p" = _
    simp
  · exact (hr 6 (by rw [start_length]; decide)).trans (start_logical n x)

/-- Places where nothing is flipped, so that all ways have the same number of places -/
abbrev idle (m : ℕ) (rows : Shares) : Shares := List.replicate m [(0, 15)] ++ rows

/-- **H-sum** for one way, for all `p`: from the numbers of the kernel to the line of the derivation -/
theorem H_way_every {n : ℕ} {e : RateCalls 31 7 n} {P : Plan} {i k : ℕ} {way : Straight} {rows : Shares} {tests : List Factors.Test} {V : Values} (on : OnWay n e.tree P i k way rows tests)
    (told : e.fact roundReads lastReads comparison startZ ((P.followed checks).run (sums 4)) V (.answers 3 [0, 1, 1, 1, 0, 0, 0, 0]))
    {m M places C : ℕ} {Ns : List ℕ} (numbers : Coefficients (idle m rows) (6 * k + 7) 15 M tests Ns) (hV : data.Fits V) (h0 : 0 ≤ V.number "p") (h1 : V.number "p" ≤ 1 / 2)
    (size : (idle m rows).length = places ∧ Ns.length = M + 1 := by exact ⟨by decide +kernel, rfl⟩) (rest : places.choose (M + 1) = C := by decide +kernel)
    (noise : e.noise = gates := by rfl) (names : (e.answers, e.gives, e.left) = (lookups, "u", "s") := by rfl) :
    e.fact roundReads lastReads comparison startZ ((P.followed checks).run (sums 4)) V (.way i [(.ge, least places 15 (.name "p") Ns), (.le, most places 15 (.name "p") Ns C (M + 1))]) := by
  obtain ⟨⟨o, K, w, agree, is, h⟩, hk, hn, T, table⟩ := on
  have hD : Answers e.decoder.decoder := by
    intro a b c
    have := told.2
    simp only [List.zipIdx_cons, List.zipIdx_nil, List.forall_mem_cons] at this
    obtain ⟨h0, h1, h2, h3, h4, h5, h6, h7, -⟩ := this
    cases a <;> cases b <;> cases c
    exacts [h0, h4, h2, h6, h1, h5, h3, h7]
  simp only [Prod.mk.injEq] at names
  refine RateCalls.H_way_curve (p := .name "p") (way := (way, Plan.decided (sums 4) K)) (by rw [Plan.paths_run, List.getElem?_map, is]; rfl) (fun x ψ hψ => ?_) numbers h0 (lt_of_le_of_lt h1 (by norm_num)) size.1 (by decide) size.2 rest
  rw [meanOf_idle]
  refine Eq.trans ?_ (way_every hD hk hn T table (fun r hr => numbers.small r (List.mem_append_right _ hr)) h hV h0 h1 (x := x) hψ)
  have same : (fun (r : ℕ → Bool) (v : List Bool) => Plan.decided (sums 4) K r = true ∧ e.Fails roundReads lastReads comparison (startZ x).length x r v) =
      fun r v => Plan.decided (sums 4) K r = true ∧ fails e.decoder.decoder x (o.at r) v := by
    funext r v
    rw [RateCalls.Fails, names.1, names.2.1, names.2.2, show (startZ x).length = 7 from rfl, ← RateCalls.agrees_right (r := r) (fun _ h => absurd h List.not_mem_nil) agree]
    exact propext (and_congr_right fun _ => happens_is ..)
  rw [RateCalls.chance, noise, same]
  rfl

/-- The range of the curves: `0 ≤ p ≤ 0.01` -/
def upTo : List (List Rate) := [[.num 0 0, .name "p", .num 1 2]]
theorem upTo_right {V : Values} (h : ∀ r ∈ upTo, (r.map (·.at V)).Pairwise (· ≤ ·)) : 0 ≤ V.number "p" ∧ V.number "p" ≤ 1 / 100 := by
  have h := h _ (List.mem_singleton.2 rfl)
  simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at h
  have e : (Rate.name "p").at V = V.number "p" := rfl
  rw [e] at h
  exact ⟨by simpa [Rate.at] using h.1.1, le_trans h.2.1 (by norm_num [Rate.at])⟩
theorem gates_every {V : Values} (h0 : 0 ≤ V.number "p") (h1 : V.number "p" ≤ 1 / 100) : gates.InRange V := by
  have : V.number "p" ≤ 3 / 4 := h1.trans (by norm_num)
  simp [Model.InRange, Model.numbers, Model.tables, gates, Rate.at, h0, this]
end LogicalQ.Noise.CatStates
