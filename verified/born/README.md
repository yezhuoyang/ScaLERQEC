# The rate of a circuit and Born's rule (begun)

`src/scalerqec/certify/lean` defines the logical error rate of a circuit by carrying each fault through the gates as a Pauli frame.
`verified/core` proves from Born's rule what a noisy circuit does. This folder is to join them: the rate is the probability that quantum
mechanics gives.

| | |
|---|---|
| done | `Born.lean`: the frame rule of the rate, gate by gate, is the one of `verified/core` (`spread_exact`) |
| done | `verified/core` builds with Lean 4.29.1 and with 4.33.1 from the same files. `Emit` and `Check` have not been tried with 4.33.1 |
| tried | `gen.py 3 3` writes a surface code whose detectors `check` settles in the kernel. For distance 5 the kernel does not finish |
| open | the sum over all faults, measurement results that belong to no operation, and a check that is fast enough for real circuits |

Lean checks it with `lake build`.
