"""Monte Carlo estimates for codes that matching cannot decode, such as LDPC codes."""

from __future__ import annotations

from functools import partial
from typing import Any

from ..decoding import bposd
from .monteLER import MonteLERcalc

# its options, if only some are given
STIMBPOSD: dict[str, Any] = {
    "max_bp_iters": 20,
    "bp_method": "product_sum",
    "osd_method": "osd0",
    "osd_order": 0,
}


class MonteLDPC(MonteLERcalc):
    """:class:`~scalerqec.Monte.monteLER.MonteLERcalc` with belief propagation and ordered
    statistics decoding for every circuit, also for those that matching can decode. The decoder is
    built anew for every circuit.

    By default this is :class:`scalerqec.bp_osd.BpOsd`. If one of the four options of BP+OSD is
    given, it is the decoder of the package stimbposd (``pip install "scalerqec[ldpc]"``), which is slower.
    The other arguments and all methods are those of MonteLERcalc.

    Args:
        max_bp_iters: Largest number of iterations of belief propagation in stimbposd. 20, if only
            another option is given.
        bp_method: "product_sum" (the default then) or "min_sum".
        osd_method: "osd0" (the default then), "osd_e" (exhaustive) or "osd_cs" (combination sweep).
        osd_order: Order of "osd_e" and "osd_cs". Higher orders decode better and take longer.
        decoder: Replaces BP+OSD.
    """

    def __init__(
        self,
        time_budget: float | None = None,
        samplebudget: int = 100000,
        MIN_NUM_LE_EVENT: int = 100,
        max_bp_iters: int | None = None,
        bp_method: str | None = None,
        osd_method: str | None = None,
        osd_order: int | None = None,
        decoder: Any = None,
        *,
        seed: int | None = None,
        workers: int | None = None,
    ) -> None:
        options = {
            "max_bp_iters": max_bp_iters,
            "bp_method": bp_method,
            "osd_method": osd_method,
            "osd_order": osd_order,
        }
        given: dict[str, Any] = {
            name: value for name, value in options.items() if value is not None
        }
        if decoder is None:
            decoder = partial(bposd, **STIMBPOSD | given) if given else "bposd"
        super().__init__(
            time_budget, samplebudget, MIN_NUM_LE_EVENT, decoder, seed=seed, workers=workers
        )

    def get_estimated_LER(self) -> float:
        """The last logical error rate."""
        return self._result().ler
