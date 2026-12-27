"""ScaLER with the BP+OSD decoder, for quantum LDPC codes."""

from __future__ import annotations

from functools import partial
from typing import Any

from ..decoding import bposd
from ..Monte.monteLDPC import STIMBPOSD
from .Scaler import Scaler


class ScalerLDPC(Scaler):
    """:class:`Scaler` with belief propagation and ordered statistics decoding (BP+OSD), also where
    PyMatching would do.

    The decoder is :class:`scalerqec.bp_osd.BpOsd`, which :class:`Scaler` takes, too, if PyMatching
    does not suit the circuit. With one of the four options below it is the one of the package
    stimbposd (``pip install "scalerqec[ldpc]"``), to compare settings or to repeat older results. This one
    needs about 100 times as long for a shot.

    Args:
        error_rate, time_budget, gamma, num_subspaces_phase2, seed, workers: As for :class:`Scaler`.
        max_bp_iters: Largest number of iterations of belief propagation in stimbposd. 20 if only
            other options are given.
        bp_method: "product_sum" (usual) or "minimum_sum".
        osd_method: "osd0" (usual), "osd_e" or "osd_cs".
        osd_order: Search depth of the ordered statistics decoder, usually 0. More iterations and a
            higher order correct more errors, and take more time.
        decoder: Another decoder, instead of BP+OSD. It cannot have the four options.
    """

    def __init__(
        self,
        error_rate: float = 0.0,
        time_budget: float = 30,
        gamma: float = 1,
        num_subspaces_phase2: int = 12,
        max_bp_iters: int | None = None,
        bp_method: str | None = None,
        osd_method: str | None = None,
        osd_order: int | None = None,
        decoder: Any = None,
        *,
        seed: int | None = None,
        workers: int = 1,
    ) -> None:
        super().__init__(
            error_rate,
            time_budget,
            gamma,
            num_subspaces_phase2,
            "bposd" if decoder is None else decoder,
            seed=seed,
            workers=workers,
        )
        self._other_decoder = decoder is not None
        self._bposd: dict[str, Any] = {}
        self.set_decoder_params(max_bp_iters, bp_method, osd_method, osd_order)

    def set_decoder_params(
        self,
        max_bp_iters: int | None = None,
        bp_method: str | None = None,
        osd_method: str | None = None,
        osd_order: int | None = None,
    ) -> None:
        """Take BP+OSD of the package stimbposd with this setting for the next runs.

        None keeps a value.
        """
        given = {
            "max_bp_iters": max_bp_iters,
            "bp_method": bp_method,
            "osd_method": osd_method,
            "osd_order": osd_order,
        }
        if given := {name: value for name, value in given.items() if value is not None}:
            if self._other_decoder:
                raise ValueError(f"only the decoder BP+OSD has this setting: {', '.join(given)}")
            self._bposd = STIMBPOSD | self._bposd | given
            self._decoder = partial(bposd, **self._bposd)

    def get_decoder_params(self) -> dict[str, Any]:
        """The setting of stimbposd. Empty if this decoder is not used."""
        return self._bposd.copy()
