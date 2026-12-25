"""Logical error rates from shots that are sorted by the number of faults (ScaLER, arXiv:2602.04921).

If f(n) is the probability that a shot with n faults fails, then

    logical error rate = sum over n of P(n faults) f(n).

The strength of the noise only enters through P(n faults), and f(n) can be measured however rare failures are, because
one can sample as many shots with n faults as one likes. The shots with the same n are called a *stratum*.

- :class:`Scaler`: the logical error rate of any circuit within a given time, and its S-curve, which is f(n) over n
- :class:`ScalerLDPC`: the same with the decoder BP+OSD, whether matching would do or not. (:class:`ScalerOptimized` is an older
  name of :class:`Scaler`.)
- :class:`LERProfile`: f(n) with its errors. It gives the logical error rate at every strength of the noise
- :class:`StratifiedLERcalc`, :class:`StratifiedScurveLERcalc`: the same with a given number of shots, as in older versions
- :class:`ModelFactory`, :class:`ModelType`: the forms of S-curves, which are :class:`OnsetScurveModel`,
  :class:`OurScurveModel` (that of the paper) and :class:`IBMScurveModel`
- :class:`LinearNoiseModel`: the logical error rate as a function of p, for noise whose probabilities are all
  proportional to p. It keeps the likelihoods of the sampled histories instead of f(n)
"""

# Re-export high-level components for easy access

from .certified import (
    AccuracyControlledProfile,
    AccuracyEstimate,
    BernsteinProfile,
    CertifiedProfile,
)
from .confidence import GeneralNoiseConfidenceBounds
from .general_noise import GeneralNoiseEstimate, GeneralNoiseProfile, LinearNoiseModel

# Export model classes and factory
from .models import (
    IBMScurveModel,
    ModelFactory,
    ModelType,
    OnsetScurveModel,
    OurScurveModel,
    ScurveModelBase,
)
from .noise_polynomial import LERPolynomial
from .profile import LERCurve, LERProfile
from .Scaler import Scaler
from .ScalerLDPC import ScalerLDPC
from .ScalerOptimized import ScalerOptimized
from .stratifiedLER import StratifiedLERcalc
from .stratifiedScurveLER import StratifiedScurveLERcalc

__all__ = [
    "AccuracyControlledProfile",
    "AccuracyEstimate",
    "BernsteinProfile",
    "CertifiedProfile",
    "GeneralNoiseConfidenceBounds",
    "GeneralNoiseEstimate",
    "GeneralNoiseProfile",
    "IBMScurveModel",
    "LERCurve",
    "LERPolynomial",
    "LERProfile",
    "LinearNoiseModel",
    "ModelFactory",
    "ModelType",
    "OnsetScurveModel",
    "OurScurveModel",
    "Scaler",
    "ScalerLDPC",
    "ScalerOptimized",
    "ScurveModelBase",
    "StratifiedLERcalc",
    "StratifiedScurveLERcalc",
]
