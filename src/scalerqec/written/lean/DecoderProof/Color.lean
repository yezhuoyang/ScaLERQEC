import DecoderProof.ColorRight
import DecoderProof.Blossom
/-!
# The decoder for color codes: what holds for the program that runs

`right` is about the program with names.  Here the same is said about the program in DecoderIR that the compiler makes, with its tables in the memory, for every
graph whose edges have at most two detectors:

* `chosen`: every answer is what a lightest second set flips, for a color whose second set is not heavier than that of any color;
* `answered`: there is an answer if all six matchings fit (`Fits`).
-/
namespace DecoderProof.IR.Named.Color
open Blossom

variable [Limits]
variable {B : Board} {M : Plan} {turns : Nat} {p : Stmt}

/-- What is asked of a plan: where the arrays `one` and `far` stand in it. -/
structure Planned (M : Plan) (p : Stmt) : Prop where
  compiles : Compiles M cmd 0 p
  one : M.arrays[1]? = some (false, .edges)
  far : M.arrays[4]? = some (false, .add .detectors (.num 1))
  has_one : .of 1 ∈ M.keys
  has_far : .of 4 ∈ M.keys

theorem suits [B.Good] (P : Planned M p) (pairs : B.Pairs) (sized : (tabled M B turns p).sized = true) : Suits B :=
  suits_of P.compiles.first P.one P.far P.has_one P.has_far pairs sized

omit [Limits] in
theorem start_is (s : Nat) : Start s (start s turns) := ⟨funext fun i => by simp [start], fun v => by simp [start], fun v => by simp [start]⟩

/-- **Every answer is a chosen one**, for every graph whose edges have at most two detectors. -/
theorem chosen [good : B.Good] (P : Planned M p) (pairs : B.Pairs) (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true) :
    (tabled M B turns p).promising.Every B.detectors fun s c => ∃ w, Chosen B (stands s B.detectors) 3 w c :=
  every P.compiles good.inside sound sized (good := fun s c => ∃ w, Chosen B (stands s B.detectors) 3 w c) fun s _ =>
    wlp_mono (p := cmd) (fun _ h => h.1) (right (sure := false) (K := 0) (s := s) (suits P pairs sized) rfl (Nat.zero_le _) (fun y => nomatch y) _ (start_is s) fun y => nomatch y)

/-- **There is an answer** if all six matchings fit, and the loops may take as many turns as their limits allow. -/
theorem answered [good : B.Good] (P : Planned M p) (pairs : B.Pairs) {n : Size} (turning : cmd.turning = some n) (enough : n.val B ≤ turns)
    (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true) {s : Nat} (fits : Fits B cap (stands s B.detectors)) :
    ∃ c, (tabled M B turns p).promising.Answers s () c ∧ ∃ w, Chosen B (stands s B.detectors) 3 w c := by
  obtain ⟨_, ranged⟩ := Option.isSome_iff_exists.1 P.compiles.ranged
  have fine := fits_of (fun _ => size_word P.compiles.first sized) ranged
  have sure : does B true cmd (fun σ => ∃ w, Chosen B (stands s B.detectors) 3 w (σ.var 0)) (start s) :=
    does_mono (p := cmd) (fun _ ⟨_, h⟩ => h.1) (wlp_does (right (sure := true) (K := cap) (suits P pairs sized) Limits.even_cap (Nat.le_refl _) (fun _ => fits) _ (start_is (turns := needs B cap) s)
      fun _ => Nat.le_refl _))
  exact answers P.compiles good.inside sound sized (good := fun c => ∃ w, Chosen B (stands s B.detectors) 3 w c)
    (wlp_mono (p := cmd) (fun _ q => q.1) (turns_enough (σ := start s turns) (left := 0) turning fine sure (by rw [Nat.zero_add]; exact enough)))

end DecoderProof.IR.Named.Color
