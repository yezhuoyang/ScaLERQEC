import ScalerProb.Code
import ScalerProb.Estimators

/-!
# `EventSampler`: shots with prescribed numbers of events

`EventSampler::run` in `sampler.cpp` gives every shot as many events as the caller wants. It draws them and returns them
together with the shots (`sample`), or the caller gives them as well (`render`). Stratified and importance sampling and the
ladder in `src/scalerqec/rare` are built on it. Here we find the law of what it returns, prove that the printed code computes
just this, and connect it with `Estimators.lean`.
-/

namespace ScalerProb

open Finset ProbabilityTheory ScalerCore ScalerCore.MiniC
open ScalerCore.Kernel (V A ty)
open scoped ENNReal NNReal

/-- `EventSampler` in `sampler.hpp`. The `rate` are the rates with which it draws: `draw_rate`, or those of the fault table. -/
structure EventSampler (words : ℕ) extends EventTable words where
  /-- `background_` -/
  background : Background words
  /-- `group_` has an entry for the null column, too. -/
  group_eq : group.size = size + 1

namespace EventSampler

variable {words : ℕ} (e : EventSampler words) {n D : ℕ}

/-! ### The law -/

/-- The law of the bits of a shot with the events `l`: these are flipped by the events (only the first of every group), and by
the background. -/
noncomputable def shot (D : ℕ) (l : List ℕ) : PMF (Fin D → Bool) :=
  (e.background.noise D).map fun x j => e.flipsOf D l j ^^ x j

/-- What `render` computes from the events of `n` shots and random words. -/
def render (D : ℕ) (l : Fin n → List ℕ) : Reader (Fin n → Fin D → Bool) :=
  (e.background.flips n D).map fun x i j => e.flipsOf D (l i) j ^^ x i j

/-- What `sample` computes from random words, for `n` shots with the numbers of events `count`: the events of each shot and its
bits. -/
def sample (D : ℕ) (count : Fin n → ℕ) : Reader (Fin n → List ℕ × (Fin D → Bool)) :=
  (Reader.lists e.event.pick (List.ofFn count)).bind fun ls =>
    (e.render D fun i : Fin n => ls.getD i []).map fun x i => (ls.getD i [], x i)

/-- The shots that `render` returns are independent, and each has the law `shot` for its events. -/
theorem law_render (l : Fin n → List ℕ) : (e.render D l).law = indep fun i => e.shot D (l i) := by
  rw [render, Reader.law_map, e.background.law_flips]
  exact indep_map (fun _ => e.background.noise D) fun i x j => e.flipsOf D (l i) j ^^ x j

/-- **The law of `EventSampler::sample`.** The shots are independent. Shot `i` has `count i` independent events, drawn from the
table `event_`, and its bits have the law `shot` for these events. -/
theorem law_sample (count : Fin n → ℕ) :
    (e.sample D count).law =
      indep fun i => (draws e.event.law (count i)).bind fun l => (e.shot D l).map fun x => (l, x) := by
  have h := Reader.law_lists_ofFn e.event.pick id count
  simp only [id_eq, PMF.map_id] at h
  rw [sample, Reader.law_bind, ← indep_bind, Alias.law, ← h, PMF.bind_map]
  congr 1
  funext ls
  rw [Reader.law_map, law_render]
  exact indep_map (fun i : Fin n => e.shot D (ls.getD i [])) fun i x => (ls.getD i [], x)

/-- The noise model of the fault table with the rates `rate`, coins and constant flips included. -/
noncomputable def noise (D : ℕ) : PMF (Fin D → Bool) := conv (e.table D).law (e.background.noise D)

/-- **The strata add up to the logical error rate.** Let `fails` say for which detector and observable bits a shot counts as a
failure. If the number of events is Poisson with the sum of the rates as its mean, and the events are drawn exactly with
probabilities proportional to the rates, then a shot fails with the same probability as in the noise model. By
`failureRate_eq_tsum`, this is `Σ_n Pois(n; Λ) f_n`, where `f_n = failAt e.columnLaw … n`. -/
theorem failureRate_eq (fails : (Fin D → Bool) → Bool) :
    failureRate e.mean e.columnLaw (fun l => (e.shot D l).map fails) = (e.noise D).map fails true := by
  rw [failureRate, noise, e.table_law, conv, PMF.bind_map, PMF.map_bind]; rfl

/-- **The error of a stratum.** `sample` draws the events from the table `event_`, whose weights are rounded. If each of its
probabilities is right up to the factors `lo` and `hi`, then so is the probability `f_n` of a failure in a shot with `n`
events, up to `lo ^ n` and `hi ^ n`. -/
theorem failAt_table (fails : (Fin D → Bool) → Bool) {lo hi : ℝ≥0∞} (hlo : ∀ c, lo * e.columnLaw c ≤ e.event.law c)
    (hhi : ∀ c, e.event.law c ≤ hi * e.columnLaw c) (n : ℕ) :
    lo ^ n * failAt e.columnLaw (fun l => (e.shot D l).map fails) n ≤ failAt e.event.law (fun l => (e.shot D l).map fails) n ∧
      failAt e.event.law (fun l => (e.shot D l).map fails) n ≤
        hi ^ n * failAt e.columnLaw (fun l => (e.shot D l).map fails) n :=
  ⟨le_failAt_of_ratio _ _ _ hlo _ _, failAt_le_of_ratio _ _ _ hhi _ _⟩

/-! ### The code -/

/-- The events of one chunk in `EventSampler::run`, and the state of the generator afterwards: the caller has `given` them, or
`scaler_draw` draws them. (`total` is the sum of the counts of the chunk, `begin[i + 1] - begin[i]`.) -/
def events (n : ℕ) (count : Array UInt64) (given : Option (Array UInt64)) (st : Array UInt64) (s : Memory) :
    Option (Array UInt64 × Array UInt64) :=
  let total := Model.first count n
  match given with
  | some ev => some (ev, st)
  | none => if total = 0 then some (#[], st) else
      (Kernel.draw.exec ty (drawCall e.event st (resize s.event total) 0 (.ofNat total))).map fun a => (a.arr .dst, a.arr .st)

/-- One chunk of `EventSampler::run`: its events, and the memory afterwards, with the shots in `out`. (The C++ code clears the
rows between `scaler_dedupe` and `apply`, not before. The call of `scaler_weigh` for `log_ratio` is left out, because it does not
change anything else; `Kernel.weigh_correct` and `Kernel.weigh_toInt` in `ScalerCore` say what it returns.) -/
def exec (n : ℕ) (count : Array UInt64) (given : Option (Array UInt64)) (st : Array UInt64) (s : Memory) :
    Option (Array UInt64 × Memory) := do
  let (ev, st) ← e.events n count given st s
  let t ← e.toEventTable.exec n count ev { s with st, out := Array.replicate (n * words) 0 }
  let u ← e.background.exec n t
  some (ev, u)

/-- What follows when the events are there. -/
theorem render_step (hn : n < 2 ^ 32) (hwords : words < 2 ^ 32) (hD : D ≤ 64 * words) {count ev st : Array UInt64}
    (h : Events n (· ≤ e.size) count ev) (hst : st.size = 4) (left : ℕ) {s : Memory}
    (stamp : ∀ v ∈ s.stamp, v.toNat ≤ s.epoch.toNat) (epoch : s.epoch.toNat + (left + n) < 2 ^ 64) :
    ∃ u, (e.toEventTable.exec n count ev { s with st, out := Array.replicate (n * words) 0 }).bind (e.background.exec n) = some u ∧
      (∀ (i : Fin n) (j : Fin D), Model.bit words u.out i j =
        ((e.render D fun i : Fin n => Model.eventsOf count ev i).run (Model.Rng.ofArray st).word).1 i j) ∧
      (∀ v ∈ u.stamp, v.toNat ≤ u.epoch.toNat) ∧ u.epoch.toNat + left < 2 ^ 64 := by
  have hsize : n * words < 2 ^ 64 := by
    have := Nat.mul_lt_mul'' hn hwords
    omega
  obtain ⟨t, ht, tok, tst, tbits⟩ := e.exec_spec (D := D) (left := left) (s := { s with st, out := Array.replicate (n * words) 0 })
    (h.mono fun c hc => ⟨by rw [e.group_eq]; omega, hc⟩) ⟨hst, by simp, by simpa using hsize, stamp, epoch⟩
  obtain ⟨u, hu, uok, _, ubits⟩ := e.background.implements hn hD left t tok
  rw [tst] at ubits
  refine ⟨u, by rw [ht]; exact hu, fun i j => ?_, uok.stamp, uok.epoch⟩
  rw [ubits, tbits i j hD, bit_zeros, Bool.false_xor, render, Reader.run_map]

/-- **`EventSampler::render`**, one chunk. The printed functions do nothing undefined, and return the function `render` of the
events that the caller gives, which are columns or the null column, and of the words of the generator. By `law_render`, these
are independent shots with these events, if the words are independent and uniform. -/
theorem render_code (hn : n < 2 ^ 32) (hwords : words < 2 ^ 32) (hD : D ≤ 64 * words) {count ev st : Array UInt64}
    (h : Events n (· ≤ e.size) count ev) (hst : st.size = 4) (left : ℕ) {s : Memory}
    (stamp : ∀ v ∈ s.stamp, v.toNat ≤ s.epoch.toNat) (epoch : s.epoch.toNat + (left + n) < 2 ^ 64) :
    ∃ u, e.exec n count (some ev) st s = some (ev, u) ∧
      (∀ (i : Fin n) (j : Fin D), Model.bit words u.out i j =
        ((e.render D fun i : Fin n => Model.eventsOf count ev i).run (Model.Rng.ofArray st).word).1 i j) ∧
      (∀ v ∈ u.stamp, v.toNat ≤ u.epoch.toNat) ∧ u.epoch.toNat + left < 2 ^ 64 := by
  obtain ⟨u, hu, h⟩ := e.render_step hn hwords hD h hst left stamp epoch
  obtain ⟨t, ht, hu⟩ := Option.bind_eq_some_iff.1 hu
  exact ⟨u, by simp only [exec, events, ht, hu, Option.bind_eq_bind, Option.bind_some], h⟩

/-- **`EventSampler::sample`**, one chunk. The printed functions do nothing undefined, and return the function `sample` of the
words of the generator: the events of each shot, and its bits. By `law_sample`, this function turns independent uniform words
into independent shots with independent events. -/
theorem sample_code (hn : n < 2 ^ 32) (hwords : words < 2 ^ 32) (hD : D ≤ 64 * words) {count st : Array UInt64}
    (size : count.size = n) (narrow : ∀ v ∈ count, v.toNat < 2 ^ 32) (hst : st.size = 4) (left : ℕ) {s : Memory}
    (stamp : ∀ v ∈ s.stamp, v.toNat ≤ s.epoch.toNat) (epoch : s.epoch.toNat + (left + n) < 2 ^ 64) :
    let shots := ((e.sample D fun i : Fin n => (count.getD i 0).toNat).run (Model.Rng.ofArray st).word).1
    ∃ ev u, e.exec n count none st s = some (ev, u) ∧
      (∀ i : Fin n, Model.eventsOf count ev i = (shots i).1) ∧
      (∀ (i : Fin n) (j : Fin D), Model.bit words u.out i j = (shots i).2 j) ∧
      (∀ v ∈ u.stamp, v.toNat ≤ u.epoch.toNat) ∧ u.epoch.toNat + left < 2 ^ 64 := by
  intro shots
  -- the events
  have hev := e.draw_events hn size narrow (Model.Rng.ofArray st).word
  set ev := Model.draw e.event.slots e.event.shift 0 (Model.first count n) (Model.Rng.ofArray st).word with ev_def
  obtain ⟨st', hst', hdraw⟩ : ∃ st' : Array UInt64, st' = ((Model.Rng.ofArray st).skip (Model.first count n)).toArray ∧
      e.events n count none st s = some (ev, st') := by
    by_cases h0 : Model.first count n = 0
    · refine ⟨st, by rw [h0]; exact (toArray_ofArray hst).symm, ?_⟩
      have : ev = #[] := Array.eq_empty_of_size_eq_zero (by rw [ev_def, Kernel.size_draw, h0])
      simp only [events, if_pos h0, this]
    · have htotal : (UInt64.ofNat (Model.first count n)).toNat = Model.first count n :=
        UInt64.toNat_ofNat_of_lt' (by
          rw [← Kernel.sum_toNat narrow hn.le]; exact UInt64.toNat_lt _)
      obtain ⟨a, ha, ast, aev⟩ := draw_code e.event 0 (.ofNat (Model.first count n)) hst ((size_resize s.event _).trans htotal.symm)
      rw [htotal] at ast aev
      exact ⟨a.arr .st, ast, by simp only [events, if_neg h0, ha, Option.map_some, aev, ev_def]⟩
  obtain ⟨h1, h2⟩ := eventsOf_lists e.event e.event_lo (n := n) (cnt := count)
    (ns := List.ofFn fun i : Fin n => (count.getD i 0).toNat) (by simp) (fun i hi => by simp [hi]) (Model.Rng.ofArray st).word
  rw [← ev_def] at h2
  -- the rows
  obtain ⟨u, hu, ubits, urest⟩ := e.render_step hn hwords hD (hev.mono fun c hc => hc.2) (st := st') (by rw [hst']; rfl) left
    stamp epoch
  obtain ⟨t, ht, hu⟩ := Option.bind_eq_some_iff.1 hu
  rw [hst', ofArray_toArray, funext (word_skip _ _)] at ubits
  have hshots : ∀ i : Fin n, shots i = (Model.eventsOf count ev i, ((e.render D fun i : Fin n => Model.eventsOf count ev i).run
      fun k => (Model.Rng.ofArray st).word (Model.first count n + k)).1 i) := fun i => by
    simp only [shots, sample, Reader.run_bind, Reader.run_map, h1, h2 _ (Fin.is_lt _)]
  refine ⟨ev, u, by simp only [exec, hdraw, ht, hu, Option.bind_eq_bind, Option.bind_some], fun i => by rw [hshots],
    fun i j => by rw [hshots]; exact ubits i j, urest⟩

end EventSampler

end ScalerProb
