"""Noise models for the tests, as people write them."""

NOISES = {
    "SD6": """
        noise SD6 (p : ℝ) ⊨ p ≤ 3/4, independent, local, each ≤ p, Pauli, ideal if p = 0 ≔
          gate₂ ↦ depolarize₂(p) after ; gate₁ ↦ depolarize(p) after ; reset ↦ flip(p) after ;
          measure ↦ flip(p) before ; idle ↦ depolarize(p)""",
    "SI1000": """
        noise SI1000 (p : ℝ) ⊨ p ≤ 1/5, independent, local, each ≤ 5·p, Pauli, ideal if p = 0 ≔
          gate₂ ↦ depolarize₂(p) after ; gate₁ ↦ depolarize(p/10) after ; reset ↦ flip(2·p) after ;
          measure ↦ flip(5·p) before ; idle ↦ depolarize(p/10) ; wait ↦ depolarize(2·p)""",
    "EM3": """
        noise EM3 (p : ℝ) ⊨ p ≤ 3/4, independent, local, each ≤ p, Pauli, ideal if p = 0 ≔
          joint ↦ uniform(p) ; gate₁ ↦ depolarize(p) after ; reset ↦ flip(p) after ; measure ↦ flip(p) before ;
          idle ↦ depolarize(p) ;""",
    "SID": """
        noise SID (p : ℝ) ⊨ p ≤ 3/4, independent, local, each ≤ w·p, Pauli, ideal if p = 0 ≔
          SPP, SPP_DAG, gate₁, gate₂, measure, joint ↦ depolarize(p) before ; reset ↦ nothing""",
    "CodeCapacity": """
        noise CodeCapacity (p : ℝ) ⊨ p ≤ 3/4, independent, local, each ≤ p, Pauli, ideal if p = 0 ≔
          gate₁, gate₂, reset, measure, joint ↦ nothing ; at round ↦ depolarize(p)""",
    "Phenomenological": """
        noise Phenomenological (p q : ℝ)
          ⊨ p ≤ 3/4, q ≤ 1, independent, local, each ≤ max(p, q), Pauli, ideal if p = 0 ∧ q = 0 ≔
          gate₁, gate₂, reset ↦ nothing ; measure, joint ↦ flip_result(q) ; at round ↦ depolarize(p)""",
    "Biased": """
        noise Biased (p η : ℝ) ⊨ p ≤ 3/4, independent, local, each ≤ p, Pauli, ideal if p = 0 ≔
          let z ≔ p·η/(1 + η) ; let o ≔ p/(1 + η) ;
          gate₂(a, b) ↦ {Z(a) : z/3, Z(b) : z/3, Z(a)·Z(b) : z/3, others : o/12} after ; gate₁ ↦ nothing ;
          RX ↦ {Z : z + o/2} after ; reset ↦ {X : o} after ; MX ↦ {Z : z + o/2} before ;
          measure ↦ {X : o} before ; idle ↦ {X : o/2, Y : o/2, Z : z}""",
    "Calibrated": """
        noise Calibrated (g : 𝒬 × 𝒬 → ℝ) (h t m : 𝒬 → ℝ)
          ⊨ g ≤ 1/50, h ≤ 1/500, t ≤ 1/500, m ≤ 1/20, independent, local, each ≤ 1/20 ≔
          gate₂(a, b) ↦ depolarize₂(g(a, b)) after ; gate₁(a) ↦ depolarize(h(a)) after ; reset ↦ nothing ;
          measure(a) ↦ flip_result(m(a)) ; idle(a) ↦ {Z : t(a)}""",
    "Uniform": """
        noise Uniform (p : ℝ) (data : Set 𝒬)
          ⊨ p ≤ 3/4, independent, local, each ≤ 2·p, Pauli, ideal if p = 0 ≔  -- arXiv:2604.21472
          RX(q) if q ∉ data ↦ flip(p) after, depolarize(p) after ;
          MX(q) if q ∉ data ↦ depolarize(p) before, flip(p) before ;
          reset ↦ flip(p) after ; measure ↦ flip(p) before ; gate₁ ↦ depolarize(p) after ;
          gate₂ ↦ depolarize₂(p) after ; at round ↦ depolarize(p)""",
    "Waiting": """
        noise Waiting (p T : ℝ) ⊨ p ≤ 1/10 ≔  -- operations take different times
          gate₂ ↦ depolarize₂(p) after ; gate₁ ↦ depolarize(p/10) after ; reset, measure ↦ nothing ;
          joint(a) ↦ nothing ; joint(a, b) ↦ flip_result(p), depolarize₂(√(p)·p) after ;
          idle during measure, reset ↦ depolarize(3/4·(1 − exp(−600/T))) ;
          idle(q) if q ≠ 3 ∧ (q ∈ quiet ∨ p ≥ 0.001) ↦ depolarize(p^2) ; idle ↦ depolarize[idle in_quiet_steps](0.0001)
        """.replace("(p T : ℝ)", "(p T : ℝ, quiet : Set 𝒬)"),
    "Lossy": """
        noise Lossy (p R : ℝ)
          ⊨ p ≤ 1/2, R ≤ 1, independent, local, each ≤ p, unreported ≤ (1 − R)·p, Pauli, ideal if p = 0 ≔
          gate₂(a, b) ↦ {erased : R·p, Z(a)·Z(b) : (1 − R)·p/2, others : (1 − R)·p/28} after ;
          gate₁ ↦ {erased : R·p, others : (1 − R)·p/3} after ; reset, measure, joint ↦ nothing ; idle ↦ erase(p/10)""",
    "Crosstalk": """
        noise Crosstalk (p : ℝ) (near : Set (𝒬 × 𝒬)) (twin : 𝒬 → 𝒬) ⊨ assume total ≤ 100·p, local ≔
          gate₂ ↦ depolarize₂(p) after ; gate₁, reset, measure ↦ nothing ;
          gate₂(a, b) with gate₂(c, d) if (b, c) ∈ near ↦ {Z(b)·Z(c) : p/10, X(b)·X(c) : p/20}[crosstalk] ;
          gate₁(a) with M(c) if c = twin(a) ↦ {Z(a) : p}""",
}
