"""Programs for the tests."""

TELEPORT = """
def Teleport (a : 𝒬) : (b : 𝒬) ⊨ X(a) ↦ X(b), Z(a) ↦ Z(b) ≔
  b ← |0⟩ ;
  x ← M(X(a)·X(b)) ;
  z ← M(Z(a)) ;
  Z(b)^x ; X(b)^z ;
  return b
"""
TRY = """
def Try (a b : 𝒬, n : ℕ) : (a b : 𝒬) ⊨ 1 ↦ Z(a)·Z(b) ≔
  match n {
    0 ⇒ abort
  | n + 1 ⇒ x ← M(X(a)) ; m ← M(Z(a)·Z(b)) ; if m { Try(a, b, n) }
  } ;
  return a, b
"""
FAULT = """def Fault (k : ℕ) (d : 𝒬^4) : (d : 𝒬^4, m f : 𝔹)
  ⊨ 1 ↦ −(−1)^f ≔
  a ← |0⟩ ; g ← |+⟩ ;
  CX(d[0], a) ; if k = 1 { Z(a) } ; CX(g, a) ; if k = 2 { Z(a) } ; CX(d[1], a) ; if k = 3 { Z(a) } ;
  CX(d[2], a) ; if k = 4 { Z(a) } ; CX(g, a) ; if k = 5 { Z(a) } ; CX(d[3], a) ;
  m ← M(Z(a)) ; f ← M(X(g))"""
RIGHT = {
    "teleport": TELEPORT,
    "bell": """def Bell : (a b : 𝒬) ⊨ 1 ↦ XX(a, b), 1 ↦ ZZ(a, b), 1 ↦ −YY(a, b) ≔
        a ← |0⟩ ; b ← |0⟩ ; H(a) ; CX(a, b)""",
    "states": """def States : (a b c d : 𝒬) ⊨ 1 ↦ Z(a), 1 ↦ −Z(b), 1 ↦ X(c), 1 ↦ −X(d) ≔
        a ← |0⟩ ; b ← |1⟩ ; c ← |+⟩ ; d ← |−⟩""",
    "parity check": """def Parity (p q : 𝒬) : (p q : 𝒬, m : 𝔹)
        ⊨ Z(p)·Z(q) ↦ (−1)^m, X(p)·X(q) ↦ X(p)·X(q), Z(p) ↦ Z(p), 1 ↦ (−1)^m·Z(p)·Z(q) ≔
        a ← |+⟩ ; CZ(a, p) ; CZ(a, q) ; m ← M(X(a)) ; return p, q, m""",
    "branches": """def Branches (a : 𝒬) : (b : 𝒬) ⊨ X(a) ↦ Z(b) ≔
        b ← |0⟩ ; x ← M(X(a)·X(b)) ; if x { Z(b) } ; H(b) ; return b""",
    "a flag": """def Flag (d : 𝒬^4) : (d : 𝒬^4, m f : 𝔹)
  ⊨ ZZZZ(d[0], d[1], d[2], d[3]) ↦ (−1)^m, 1 ↦ (−1)^f, Z(d[0]) ↦ Z(d[0]), XX(d[0], d[1]) ↦ XX(d[0], d[1]) ≔
  a ← |0⟩ ; g ← |+⟩ ;
  CX(d[0], a) ; CX(g, a) ; CX(d[1], a) ; CX(d[2], a) ; CX(g, a) ; CX(d[3], a) ;
  m ← M(Z(a)) ; f ← M(X(g))""",
    "a result seen twice": """def Twice (a b : 𝒬) : (a b : 𝒬) ⊨ X(a)·X(b) ↦ X(a)·X(b), Z(a)·Z(b) ↦ −Z(a)·Z(b) ≔
        m ← M(X(a)·X(b)) ; n ← M(X(a)·X(b)) ; if m ≠ n { H(a) } else { X(b) }""",
    "conditions on numbers": """def Ghz : (q : 𝒬^5) ⊨ 1 ↦ ∏ i ∈ {0..4}, X(q[i]), 1 ↦ Z(q[0])·Z(q[4]) ≔
        for i ∈ {0..4} { if i = 0 { q[i] ← |+⟩ } else { q[i] ← |0⟩ } } ;
        for i ∈ {0..4} with 1 ≤ i ≤ 4 ∧ i ≠ 5 { CX(q[i − 1], q[i]) }""",
    "a qubit that becomes a part": """def Put (a : 𝒬) : (q : 𝒬^3) ⊨ X(a) ↦ ∏ i ∈ {0..2}, X(q[i]), Z(a) ↦ Z(q[1]), 1 ↦ Z(q[0])·Z(q[2]) ≔
        q[0] ← |0⟩ ; q[1] ← a ; q[2] ← |0⟩ ; CX(q[1], q[0]) ; CX(q[1], q[2])""",
    "another name in both branches": """def Either (a g : 𝒬) : (q : 𝒬^3, m : 𝔹) ⊨ Z(a) ↦ (−1)^m·Z(q[1]), 1 ↦ Z(q[0])·Z(q[2]) ≔
        m ← M(Z(g)) ; if m { X(a) ; q[1] ← a } else { q[1] ← a } ;
        for i ∈ {0..2} with i ≠ 1 { q[i] ← |0⟩ } ; return q, m""",
    "sign that is no sum": """def And (a b c : 𝒬) : (c : 𝒬, m n : 𝔹) ⊨ X(c) ↦ (−1)^(m ∧ n)·X(c) ≔
        m ← M(X(a)) ; n ← M(X(b)) ; if m { if n { Z(c) } } ; return c, m, n""",
    "discarded shots": """def Post (a : 𝒬) : (b : 𝒬) ⊨ X(a) ↦ X(b), Z(a) ↦ Z(b) ≔
        b ← |0⟩ ; x ← M(X(a)·X(b)) ; if x { abort } ; z ← M(Z(a)) ; if z { abort } ; return b""",
    "different numbers of results": """def Uneven (a b : 𝒬) : (a : 𝒬, r : 𝔹) ⊨ 1 ↦ (−1)^r·Z(a) ≔
        x ← M(X(a)) ; if x { M(X(b)) ; M(Z(b)) ; r ← M(Z(a)) } else { r ← M(Z(a)) } ; return a, r""",
    "one program in another": TELEPORT
    + """def Twice (a : 𝒬) : (c : 𝒬) ⊨ X(a) ↦ X(c), Z(a) ↦ Z(c) ≔
        b ← Teleport(a) ; c ← Teleport(b) ; return c""",
    "a program that discards shots": """
def Check (a : 𝒬) : (a : 𝒬) ≔ b ← |0⟩ ; CX(a, b) ; m ← M(Z(b)) ; if m { abort } ; H(a) ; H(a)
def T (a : 𝒬) : (a : 𝒬) ⊨ 1 ↦ Z(a), Z(a) ↦ Z(a) ≔ a ← Check(a)""",
    "recursion": TRY,
    "recursion in the other branch": """def Other (a b : 𝒬, n : ℕ) : (a b : 𝒬) ⊨ 1 ↦ −Z(a)·Z(b) ≔
        match n { 0 ⇒ abort | n + 1 ⇒ H(a) ; m ← M(Z(a)·Z(b)) ;
          if m { } else { X(b) ; H(b) ; Other(a, b, n) } } ; return a, b""",
    "recursion without a decision": """def Always (a : 𝒬, n : ℕ) : (a : 𝒬) ⊨ X(a) ↦ X(a), Z(a) ↦ Z(a) ≔
        match n { 0 ⇒ skip | n + 1 ⇒ H(a) ; H(a) ; Always(a, n) } ; return a""",
    # examples 1, 3, 4 of the list
    "five qubits, C_XYZ": """def T (a : 𝒬^5) : (a : 𝒬^5)
        ⊨ XXXXX(a) ↦ YYYYY(a), ZZZZZ(a) ↦ XXXXX(a), YYYYY(a) ↦ ZZZZZ(a), XZZXI(a) ↦ YXXYI(a) ≔ C_XYZ(a)""",
    "seven qubits, S": """def P (a : 𝒬^7) : (a : 𝒬^7) ⊨ XXXXXXX(a) ↦ YYYYYYY(a), Y(a₀) ↦ −X(a₀) ≔ S(a)""",
    "four qubits, H": """def F (a : 𝒬^4) : (a : 𝒬^4) ⊨ XXXX(a) ↦ ZZZZ(a), XXII(a) ↦ ZZII(a), YYYY(a) ↦ YYYY(a) ≔
        H(a)""",
    "loop": """def Cat : (q : 𝒬^6) ⊨ 1 ↦ ∏ i ∈ {0..5}, X(q[i]), 1 ↦ Z(q₀)·Z(q₅) ≔
        for i ∈ {0..5} { q[i] ← |0⟩ } ; H(q₀) ; for i ∈ {0..4} { CX(q[i], q[i + 1]) } ; return q""",
}

# what is wrong with it
WRONG = {
    "no correction": (
        "def A (a : 𝒬) : (b : 𝒬) ⊨ Z(a) ↦ Z(b) ≔ b ← |0⟩ ; x ← M(XX(a, b)) ; z ← M(Z(a)) ; return b",
        "destroys Z(b)",
    ),
    "wrong result": (
        TELEPORT.replace("X(b)^z", "X(b)^x"),
        "measuring X(a)·X(b) destroys",
    ),
    "wrong sign": (
        "def A (a : 𝒬^7) : (a : 𝒬^7) ⊨ XXXXXXX(a) ↦ −YYYYYYY(a) ≔ S(a)",
        "needs −XXXXXXX(a) at the beginning",
    ),
    "wrong gate": (
        "def A (a : 𝒬^7) : (a : 𝒬^7) ⊨ XXXXXXX(a) ↦ YYYYYYY(a) ≔ S_DAG(a)",
        "needs −XXXXXXX(a) at the beginning",
    ),
    "impossible": (
        "def A (a : 𝒬) : (a : 𝒬) ⊨ X(a) ↦ Z(a), Z(a) ↦ Z(a) ≔ H(a)",
        "needs X(a) at the beginning",
    ),
    "sign that is not there": (
        "def A (a : 𝒬) : (a : 𝒬, m : 𝔹) ⊨ 1 ↦ Z(a) ≔ m ← M(Z(a)) ; return a, m",
        "needs Z(a) = 1 at the beginning, and nothing says so",
    ),
    "only one branch": (
        "def A (a b : 𝒬) : (b : 𝒬) ⊨ X(b) ↦ X(b) ≔ m ← M(X(a)) ; if m { H(b) } ; return b",
        "no operator becomes",
    ),
    "recursion that ends wrong": (
        TRY.replace("0 ⇒ abort", "0 ⇒ skip"),
        "needs Z(a)·Z(b) = 1 at the beginning",
    ),
    "recursion that spoils it": (
        TRY.replace("if m { Try(a, b, n) }", "if m { Try(a, b, n) } else { X(a) }"),
        "the other sign is certain",
    ),
}
WRONG["recursion that spoils it"] = (WRONG["recursion that spoils it"][0], "")
# two cases are needed: no line has one operator that is right for both results
TWO = """def Two (a b : 𝒬) : (a b c : 𝒬, m : 𝔹) ⊨ X(b) ↦ Y(a)·X(b)·Z(c) ≔
  c ← |0⟩ ; CY(b, a) ; m ← M(Y(a)) ; if m { SQRT_X(b) } else { CY(c, a) ; CZ(c, b) }"""
