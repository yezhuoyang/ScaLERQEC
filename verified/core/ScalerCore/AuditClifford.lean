import ScalerCore.Audit
import ScalerCore.Flows
import ScalerCore.FrameSampler

/-!
# What the theorems about circuits rest on

The main theorems about gates, frames, certificates and quantum mechanics, in the order in which they build on each
other, with their axioms. `#audit` (see `ScalerCore/Audit.lean`) refuses everything but Lean's three standard axioms.
-/

namespace ScalerCore.Clifford

-- T2. The matrices of the 46 gates are unitary, and every row of the gate table that the C++ code uses is conjugation by them.
#audit table_unitary table_correct

-- What several faults do together, and what an error on several qubits does, is the XOR of what the parts do alone.
#audit run_xor flips_alone flips_product

-- T1. One walk from the end of a circuit to its start finds what every error at every place flips, and every wrong result.
#audit sens_right flips_error flips_flip

-- If the checker accepts a certificate, then every set that the C++ compiler claims in it is what the frame simulation gives.
#audit check_sound

-- Frames describe quantum mechanics: a circuit with faults is the ideal circuit with some results flipped, followed by a
-- Pauli operator, for every single course of events and hence for all probabilities.
#audit branches_shifted mean_faults

-- The probabilities of all courses of events add up to 1, so none has been forgotten.
#audit weight_total

-- Without noise, the outputs that are possible differ by gauge sets, and all of them have the same probability.
#audit possible_outputs weight_uniform exists_possible

-- Together: for a certificate that the checker accepts, the samplers draw from the distribution of quantum mechanics.
#audit sampler_law

-- What a circuit does to a logical operator: flows of single operations, and how they are put together.
#audit Flow.comp Flow.mul Flow.certain Flow.probability
#audit flow_gate1 flow_gate2 flow_measure flow_result flow_reset flow_feedback flow_elsewhere

/-! ### An example

`H 0`, then two measurements of `Z`. Detector 0 is the first result, detector 1 compares both. An X error happens between the
measurements. The hypotheses of `sampler_law` hold by evaluation, and the probabilities are what one expects: detector 0 is a fair
coin, and detector 1 always sees the error. -/

private def before : List Op := [.gate1 table[13] 0, .measure false [⟨0, false, true⟩], .detector [1]]
private def behind : List Op := [.measure false [⟨0, false, true⟩], .detector [1, 2]]
private def noisy : List Op := before ++ .error [⟨0, true, false⟩] :: behind
private def certificate : Certificate := (before ++ behind).map .op ++ [.coin [0]]

example {o : Nat → Bool} (ho : Possible 1 (ideal noisy) o) (φ : (Nat → Bool) → Int) :
    mean 1 noisy (zeros 1) (fun _ o' => φ o') = sumCoins [fun i => decide (i ∈ [0])] φ (fun i => o i ^^ outputs noisy i) / 2 ^ 1 :=
  sampler_law (cert := certificate) (by decide +kernel) rfl (by decide +kernel) ho φ

#guard table[13].name = "H"
#guard mean 1 noisy (zeros 1) (fun _ o => if o 0 then 1 else 0) = 1 / 2
#guard mean 1 noisy (zeros 1) (fun _ o => if o 1 then 1 else 0) = 1
#guard mean 1 (ideal noisy) (zeros 1) (fun _ o => if o 1 then 1 else 0) = 0

end ScalerCore.Clifford
