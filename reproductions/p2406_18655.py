"""Six rounds of the bicycle code [[72,12,6]] with noise at every operation, as in Hillmann et al. 2025 (arXiv:2406.18655): a lower end for every decoder.

The circuit and its noise are those of arXiv:2403.18901, so this is the theorem of p2403_18901.py. The published decoders are BP+LSD of several orders. There is no upper end,
so no number is reproduced by this.

    python reproductions/p2406_18655.py          # the lower end at each published p
    python reproductions/p2406_18655.py folder   # writes the file for Lean
"""

from about import main
from p2403_18901 import about

ABOUT = about(
    "2406.18655",
    ("Bicycle codes, BP+LSD, main figure", "Bicycle codes, BP+LSD, 30 iterations"),
    "BP+LSD",
    " of that program",
)

if __name__ == "__main__":
    main(ABOUT)
