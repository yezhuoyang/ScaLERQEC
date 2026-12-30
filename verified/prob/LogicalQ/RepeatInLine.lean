import LogicalQ.RepeatLines
import LogicalQ.StepsSame
/-!
# A long round is a call

`AverageCalls.right` compares a round with the call, one list of operations for each qubit.  For distance 7 and 9 this takes too much memory.  If the operations are written in the order of the program, it is
enough to go once through both lists.  And the kernel looks at one check after the other: `keeps_each`.
-/
set_option linter.dupNamespace false
namespace LogicalQ
open Noise
variable {m n : ℕ}

/-- `AverageCalls.right`, where the operations stand in the order of the program -/
def AverageCalls.rightInLine (e : AverageCalls m n) : Bool :=
  e.body.inputs.length = 1 && e.body.outputs.length = 2 && (port e.body.outputs 0).qubits = (port e.body.inputs 0).qubits && e.own = List.range e.own.length &&
    e.one.named && e.one.complete && e.noise.atOperations && e.turns.zipIdx.all fun x =>
      inLine n (e.ops.map (Noise.onto (e.place x.2))) (Noise.allOps x.1.does) && Experiment.plain (Noise.clean x.1.circuit) && x.1.adds = 1

theorem AverageCalls.right_of {e : AverageCalls m n} (h : e.rightInLine = true) : e.right = true := by
  simp only [rightInLine, Bool.and_eq_true, List.all_eq_true] at h
  simp only [right, Bool.and_eq_true, List.all_eq_true]
  refine ⟨h.1, fun x hx => ?_⟩
  have := h.2 x hx
  simp only [isCall, Bool.and_eq_true]
  exact ⟨⟨sameOps_of this.1.1, this.1.2⟩, this.2⟩

/-- **One check after the other**: then the kernel forgets what it has remembered for the one before. -/
theorem keeps_each {K : List ScalerCore.Clifford.Product} {c : List ScalerCore.Clifford.Op} (h : ∀ Q ∈ K, keepsSigns n [Q] c = true) : keepsSigns n K c = true :=
  List.all_eq_true.2 fun Q hQ => by simpa [keepsSigns] using h Q hQ
end LogicalQ
