"""Codes and programs as Python functions: how they are read.

.. code-block:: python

    from scalerqec.logicalq import *

    @code
    def Rep3():
        ensures(parameters(3, 1, 1), X̄ == X[0] * X[1] * X[2], Z̄ == Z[0])
        return Z[0] * Z[1], Z[1] * Z[2]

    @program
    def Wait(q: Rep3):
        d = bits(2)
        for i in range(2):
            d[i] = measure(S[i](q))
        ensures(X̄(q) >> X̄(q), Z̄(q) >> Z̄(q), all(1 >> (-1) ** d[i] for i in range(2)))
        return q, d

    print(Wait)               # the text, which Lean checks
    print(Wait.python)        # the function, also for a program that comes from a text

The function is read, not called, see :mod:`scalerqec.language.python`. Both give the same tree as a text.

=====================================================  ==========================================================
in Python                                              in the text
=====================================================  ==========================================================
``d: ℕ``, ``x: 𝔹``, ``a: 𝒬``, ``q: Rep3``              ``(d : ℕ, x : 𝔹, a : 𝒬, q : Rep3)``
``requires(q in Surface(d), x in 𝔹**n)``               ``(q : Surface(d), x : 𝔹^n)``: types with numbers
``q in Rep3[s]``, ``q: Rep3[...]``                     ``q : Rep3[s]``, ``q : Rep3[?]``
``ensures(P >> Q)``                                    ``P ↦ Q``
``ensures(all(P >> Q for i in range(n)))``             ``P ↦ Q | i ∈ {0..n − 1}``. ``*(P >> Q for …)`` is the same
``ensures(s in 𝔹**n)``                                 the type of the result ``s``, if it does not follow
``S[i](q)``, or ``Rep3.S[i](q)`` for a block of Rep3   ``S[i](q)``. For bits m, ``Rep3.S[i](m)`` is a sum
``a = zero()``, ``one()``, ``plus()``, ``minus()``     ``a ← |0⟩``, ``|1⟩``, ``|+⟩``, ``|−⟩``
``m = measure(P)``                                     ``m ← M(P)``
``s = [measure(P) for i in range(n) if i % 2 == 0]``   ``s ← ⟨M(P) | i ∈ {0..n − 1} with i % 2 = 0⟩``
``d = bits(n)``, ``z = qubits(n)``                     nothing, or the type of the result
``X(b, when=z)``, ``apply(P, when=z)``                 ``X(b)^z``, ``P^z``
``if m: … else: …``                                    ``if m { … } else { … }``
``for r in range(a, b):``, ``if r != c:``              ``for r ∈ {a..b − 1} with r ≠ c { … }``
``match n:``, ``case 0:``, ``case _:``                 ``match n { 0 ⇒ … | n + 1 ⇒ … }``. ``n - 1`` is the ``n`` there
``abort()``, ``tick()``, ``skip()``                    ``abort``, ``tick``, ``skip``
``and or not ^``, ``== != <= >=``, ``a // b``          ``∧ ∨ ¬ ⊕``, ``= ≠ ≤ ≥``, ``a/b``
``prod(P for i in range(n))``                          ``∏ i ∈ {0..n − 1}, P``
``parameters(n, k, d)``, ``at_least(d)``               ``⟦n, k, d⟧``, ``≥ d``
``return [P for i in range(n)] + [Q]``                 ``⟨P | i ∈ {0..n − 1}, Q⟩``
``return "XZZXI", "IXZZX"``                            ``⟨XZZXI, IXZZX⟩``
``return {X: A, Z: B}``                                ``⟨X: A, Z: B⟩``
``h = [[1, 0], [0, 1]]``, ``x, y = cyclic(12, 6)``     ``where h = [10, 01], x, y ∈ ℤ₁₂ × ℤ₆``
``identity(n)``, ``A.T``, ``A @ B``, ``kron(A, B)``    ``1[n]``, ``Aᵀ``, ``A·B``, ``A ⊗ B``
``block([[A, B], [C, D]])``                            ``[A | B, C | D]``
``return Outer(m) @ Inner(d)``                         ``Outer(m) ∘ Inner(d)``
=====================================================  ==========================================================
"""
