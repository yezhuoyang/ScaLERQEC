"""An older name of :class:`~scalerqec.Stratified.Scaler`."""

from .Scaler import Scaler


class ScalerOptimized(Scaler):
    """The same as :class:`Scaler`, kept for older scripts.

    It was meant to distribute the shots over the strata in the best way. The methods behind :class:`Scaler` do that
    now, and :class:`Scaler` chooses the best of them.
    """
