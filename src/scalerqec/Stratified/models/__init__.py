"""S-curves: formulas for f(n) = P(failure | n faults).

* :class:`OnsetScurveModel`: the number of sets of n0 faults, with small corrections. The default, and the only one
  whose errors were checked where it is extrapolated
* :class:`OurScurveModel`: the form of the ScaLER paper, a logistic curve with a pole at the onset
* :class:`IBMScurveModel`: a power law that saturates

The logical error rate never depends on them: :class:`~scalerqec.Stratified.Scaler` measures it.
"""

from .base import ScurveModelBase
from .factory import ModelFactory, ModelType
from .ibm_model import IBMScurveModel
from .onset_model import OnsetScurveModel
from .our_model import OurScurveModel

__all__ = ["IBMScurveModel", "ModelFactory", "ModelType", "OnsetScurveModel", "OurScurveModel", "ScurveModelBase"]
