"""What happens if the noise is too strong for a proof without samples."""

from fractions import Fraction

import pytest
import stim

from scalerqec.certify import (
    Certificate,
    Claim,
    Conformance,
    Estimate,
    Unsupported,
    certify,
    routes,
)
from scalerqec.certify.codes import bicycle, phenomenological
from scalerqec.certify.model import TooStrong, read_circuit, scaled

from .test_strata import exact_rates, matching, surface

MIXED = stim.Circuit(
    """
    R 0 1
    REPEAT 3 {
        PAULI_CHANNEL_1(0.1, 0.2, 0.3) 0
        DEPOLARIZE2(0.15) 0 1
        H 0
    }
    E(0.4) X0 Z1
    MPP(0.02) X0*X1
    MR(0.03) 0
    M 1
    MPAD(0.5) 0
    DETECTOR(1, 2) rec[-1]
    OBSERVABLE_INCLUDE(0) rec[-2]
    """
)


class TestScaled:
    @pytest.mark.parametrize("circuit", [surface(2), MIXED], ids=["surface", "mixed"])
    def test_every_fault(self, circuit):
        text, r = str(circuit), Fraction(1, 100)
        old, new = read_circuit(circuit), read_circuit(scaled(circuit, r))
        assert str(circuit) == text
        assert len(old.ops) == len(new.ops)
        assert (old.detectors, old.observables) == (new.detectors, new.observables)
        for a, b in zip(old.ops, new.ops):
            if a[0] == "noise":
                assert [(r * f.p, *f[1:]) for f in a[1]] == [tuple(f) for f in b[1]]
            else:
                assert a == b

    def test_no_change(self):
        assert scaled(MIXED, Fraction(1)) == MIXED


def answer(route, *, bound=None, rate=0.0, faults=3):
    """A certificate as the routes return it."""
    good = Conformance(1000, 0, 0, 0)
    claims = [] if bound is None else [Claim("bound", "", None, Fraction(bound))]
    out = Certificate(route, claims, None, faults=faults)
    out.estimate = Estimate(rate, rate / 10, 0.0, 1.0, 2000, 500, good, good)
    out.stratified = lambda circuit, decoder, **options: answer("strata")
    return out


class TestChoice:
    """The branches of ``route="auto"``, where the routes themselves are replaced."""

    # with 0.4 and 14 faults in a run on average
    weak, strong = (phenomenological(*bicycle("bb72"), rounds=6, p=p, q=p) for p in (5e-4, 2e-2))

    @pytest.fixture
    def said(self, monkeypatch, tmp_path):
        """Runs ``certify`` and tells which routes it has asked, and what it has said."""

        def run(circuit, first, *, faults=3, **options):
            asked, told = [], []

            def ask(name, result):
                def route(*_, **__):
                    asked.append(name)
                    if isinstance(result, Exception):
                        raise result
                    return result

                return route

            monkeypatch.setattr(routes, "cluster_route", ask("cluster", first))
            monkeypatch.setattr(
                routes, "_harmless", ask("harmless", answer("cluster", bound="0.01", faults=faults))
            )
            monkeypatch.setattr(routes, "sampled_route", ask("sampled", answer("sampled")))
            result = certify(circuit, directory=tmp_path, tell=told.append, **options)
            return result.route, asked, " ".join(told)

        return run

    def test_good_bound(self, said):
        """A proof without samples is kept if it says about as much as the samples would."""
        assert said(self.weak, answer("cluster", bound="0.0003", rate=1e-6))[:2] == (
            "cluster",
            ["cluster"],
        )

    def test_poor_bound(self, said):
        """The same certificate says how many faults are harmless."""
        route, asked, told = said(self.weak, answer("cluster", bound="0.02", rate=1e-6))
        assert (route, asked) == ("strata", ["cluster"])
        assert "the bound 0.02 is far above the limit that 100000 shots can show" in told

    def test_no_bound(self, said):
        """There is a certificate for weaker noise."""
        route, asked, told = said(self.weak, TooStrong("the noise is too strong"))
        assert (route, asked) == ("strata", ["cluster", "harmless"])
        assert "the noise is too strong" in told

    @pytest.mark.parametrize(
        "first", [TooStrong("the noise is too strong"), answer("cluster", bound="0.9", rate=1e-4)]
    )
    def test_many_faults(self, first, said):
        """Runs with many faults are sampled even if most runs have many faults: this is never worse
        than all runs.
        """
        route, asked, _ = said(self.strong, first)
        assert route == "strata" and asked[0] == "cluster" and "sampled" not in asked

    @pytest.mark.parametrize("shots", [0, 999])
    def test_few_shots(self, shots, said):
        """Then only a proof is possible."""
        with pytest.raises(
            Unsupported, match="route='strata' with at least 1000 shots is possible"
        ):
            said(self.weak, TooStrong("the noise is too strong"), shots=shots)
        assert (
            said(self.weak, answer("cluster", bound="0.02", rate=1e-6), shots=shots)[0] == "cluster"
        )

    def test_other_reasons(self, said):
        with pytest.raises(Unsupported, match="no proof with logical operators: a strange circuit"):
            said(self.weak, Unsupported("a strange circuit"))


class TestWithLean:
    def test_strata(self, library, tmp_path):
        """The noise is too strong for a bound, so the certificate is about weaker noise, and the
        samples are not.
        """
        circuit = surface(1, 0.04)
        with pytest.raises(TooStrong):
            certify(circuit, route="chain", shots=0)
        out = certify(circuit, route="strata", shots=20_000, seed=1, directory=tmp_path)
        assert (out.route, out.faults, out.confidence) == ("strata", 2, "0.999")
        assert stim.Circuit.from_file(tmp_path / "circuit.stim") == scaled(circuit, Fraction(1, 10))
        assert stim.Circuit.from_file(tmp_path / "Strata1.stim") == circuit
        # the decoder has the weights for the strong noise
        many, rates = exact_rates(circuit, matching(circuit)[0])
        true = many[0] * rates[0]
        assert true < out.limit < 1.3 * true
        assert Certificate.load(tmp_path).route == "chain"
