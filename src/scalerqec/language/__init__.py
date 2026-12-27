"""Programs as text. So far there is the lower layer, `clifford`: circuits of Stim, with names for
results and with decisions, and `rules`, which checks them before they run.
"""

from . import clifford, rules
from .source import LanguageError, Node, Place

__all__ = ["LanguageError", "Node", "Place", "clifford", "rules"]
