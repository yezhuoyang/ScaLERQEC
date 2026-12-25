"""S-curves by name."""

from __future__ import annotations

from enum import Enum
from typing import Any

from .base import ScurveModelBase
from .ibm_model import IBMScurveModel
from .onset_model import OnsetScurveModel
from .our_model import OurScurveModel


class ModelType(Enum):
    """The forms of S-curves in this package.

    Attributes:
        ONSET: The number of the smallest failing sets, with small corrections (:class:`OnsetScurveModel`). The default.
        OUR_MODEL: The form of the ScaLER paper (:class:`OurScurveModel`).
        IBM_MODEL: A power law that saturates (:class:`IBMScurveModel`).
    """

    ONSET = "onset"
    OUR_MODEL = "our_model"
    IBM_MODEL = "ibm_model"


class ModelFactory:
    """Creates S-curves by type.

    Example::

        model = ModelFactory.create(ModelType.ONSET, t=3)
        models = ModelFactory.create_all(t=3, gamma=1)
    """

    _registry: dict[ModelType, type[ScurveModelBase]] = {
        ModelType.ONSET: OnsetScurveModel,
        ModelType.OUR_MODEL: OurScurveModel,
        ModelType.IBM_MODEL: IBMScurveModel,
    }

    @classmethod
    def register(cls, model_type: ModelType, model_class: type[ScurveModelBase]) -> None:
        """Use another class for a type."""
        cls._registry[model_type] = model_class

    @classmethod
    def get_model_class(cls, model_type: ModelType) -> type[ScurveModelBase]:
        """The class for a type."""
        if model_type not in cls._registry:
            raise ValueError(f"unknown model type {model_type!r}: choose from {', '.join(map(str, cls._registry))}")
        return cls._registry[model_type]

    @classmethod
    def create(cls, model_type: ModelType, **kwargs: Any) -> ScurveModelBase:
        """A new S-curve. The arguments are those of :class:`ScurveModelBase`: ``t``, ``gamma`` and ``saturation``."""
        return cls.get_model_class(model_type)(**kwargs)

    @classmethod
    def create_all(cls, **kwargs: Any) -> dict[ModelType, ScurveModelBase]:
        """One new S-curve of every type."""
        return {model_type: cls.create(model_type, **kwargs) for model_type in cls._registry}

    @classmethod
    def available_models(cls) -> list[ModelType]:
        """All types."""
        return list(cls._registry)
