"""The two theorems of docs/one_example.md as texts: three qubits with a majority vote, and five qubits with a table."""

THREE = """\
code Rep3 ⊨ ⟦3, 1, 1⟧, X̄ = XXX, Z̄ = ZII ≔ ⟨ZZI, IZZ⟩

def Wait (q : Rep3) : (q : Rep3, d : 𝔹^2)
     ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), 1 ↦ (−1)^d[i] | i ∈ {0..1} ≔
  for i ∈ {0..1} { d[i] ← M(S[i](q)) } ;
  return q, d

noise Flip (p : ℝ) ⊨ p ≤ 1/2, independent, local, Pauli, at round = p ≔
  at round ↦ {X : p} ; joint ↦ nothing

-- For a repetition code: detector d compares the qubits d and d + 1, and the logical operator is read on
-- qubit 0. T[i] is 1 if qubit i has flipped.
decoder Majority (g : Graph, s : Syndrome)
    ⊨ total,
      ∀ T, 2·|T| < g.edges ∧ G(g): { s = ∂T } ↦ { c = L(T) }
    where G(g) ≔ g.edges = g.detectors + 1               -- G(g) says which code this is
               ∧ (∀ d < g.detectors, g.near[d] = {d, d + 1})
               ∧ ∀ e < g.edges, g.flips[e] = (e = 0) ≔ {
  x ← 0 ; w ← 0 ;
  for d < g.detectors
      invariant x = T[0] ⊕ T[d]                          -- whether qubit d differs from qubit 0
      invariant w = Σ 1 ≤ i < d + 1, (T[0] ⊕ T[i]) {     -- how many of the qubits up to d do
    x ← x ⊕ s[d] ; w ← w + x
  } ;
  return w > g.detectors − w                             -- most of them do: then qubit 0 has flipped
}

theorem Rep3Memory (p : ℝ) (x : 𝔹)
  ⊨ 0 ≤ p ≤ 1/2, { q : Rep3, Z̄(q) = (−1)^x } ↦ { ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ] = 3·p² − 2·p³ }
  ≔ q, d ← Wait(q) ∥ Flip(p) ∥ c ← Majority(d)
"""

# Qubit 2 has no noise, so T[2] = 0, and s[0] ⊕ s[1] = T[0] ⊕ T[2] = T[0].
FIRST = """\
decoder FirstOfTwo (g : Graph, s : Syndrome)
    ⊨ total,
      ∀ T, T[2] = 0 ∧ G(g): { s = ∂T } ↦ { c = L(T) }
    where G(g) ≔ g.edges = 3
               ∧ g.detectors = 2
               ∧ (∀ d < g.detectors, g.near[d] = {d, d + 1})
               ∧ ∀ e < g.edges, g.flips[e] = (e = 0) ≔ { return s[0] ⊕ s[1] }
"""

FIVE = """\
code Five ⊨ ⟦5, 1, 3⟧, X̄ = XXXXX, Z̄ = ZZZZZ ≔ ⟨XZZXI, IXZZX, XIXZZ, ZXIXZ⟩

def Wait (q : Five) : (q : Five, d : 𝔹^4)
     ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), 1 ↦ (−1)^d[i] | i ∈ {0..3} ≔
  for i ∈ {0..3} { d[i] ← M(S[i](q)) } ;
  return q, d

noise Depolarize (p : ℝ) ⊨ p ≤ 3/4, independent, local, Pauli, at round = p ≔
  at round ↦ depolarize(p) ; joint ↦ nothing

-- For a code that corrects one error, with up to 32 checks. Each edge of the graph is an error, such as
-- X on qubit 2, and g.ends has the checks that see it.
decoder Lookup (g : Graph, s : Syndrome)
    ⊨ total,
      ∀ T, |T| ≤ 1 ∧ G(g): { s = ∂T } ↦ { c = L(T) }
    where G(g) ≔ g.detectors ≤ 32 ∧ ∀ e < g.edges, g.ends[e] ≠ ∅ ∧ ∀ f < e, g.ends[e] ≠ g.ends[f] ≔ {
  out ← 0 ; seen ← 0 ;
  for d < g.detectors
      invariant seen = Σ i < d, (s[i] << i) { seen ← seen + (s[d] << d) } ;
  for e < g.edges
      invariant out = ⊕ f < e, T[f]·g.flips[f] {
    own ← 0 ;
    for d ∈ g.ends[e]
        invariant own + (Σ i ∈ rest, (1 << i)) = Σ i ∈ g.ends[e], (1 << i) { own ← own + (1 << d) } ;
    if own = seen { out ← g.flips[e] }
  } ;
  return out
}

theorem FiveMemory (p : ℝ)
  ⊨ 0 ≤ p ≤ 1/3, { q : Five, r : 𝒬, X̄(q) = X(r), Z̄(q) = Z(r) }
    ↦ { 10·p²·(1 − p)³ ≤ ℙ[ X̄(q) ≠ (−1)^c[0]·X(r) ∨ Z̄(q) ≠ (−1)^c[1]·Z(r) ] ≤ 10·p² }
  ≔ q, d ← Wait(q) ∥ Depolarize(p) ∥ c ← Lookup(d)
"""
