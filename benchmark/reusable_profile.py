"""One LERProfile of a circuit, evaluated at five error rates and compared with Monte Carlo.

    python benchmark/reusable_profile.py

About half a minute. The decoder is built once, for p = 0.001, and used for all error rates: the profile assumes this.
The profile, a figure and the numbers go to experiment_results/profile_validation, which is not in git.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import stim

from scalerqec.decoding import Decoder
from scalerqec.QEC import SIDNoiseModel
from scalerqec.rare import Experiment, monte_carlo
from scalerqec.Stratified import LERProfile, Scaler

ROOT = Path(__file__).resolve().parents[1]
CIRCUIT = ROOT / "stimprograms" / "surface" / "surface3"


def main(output=ROOT / "experiment_results" / "profile_validation"):
    output.mkdir(parents=True, exist_ok=True)
    Scaler(time_budget=15).profile_from_file(CIRCUIT, 3, decoder_reference_p=0.001).save(output / "surface3-profile.json")
    profile = LERProfile.load(output / "surface3-profile.json")

    quiet = stim.Circuit.from_file(CIRCUIT).without_noise()
    decoder = Decoder(SIDNoiseModel(0.001).apply(quiet))
    rows = []
    for p in (0.001, 0.002, 0.005, 0.01, 0.02):
        check = monte_carlo(Experiment(SIDNoiseModel(p).apply(quiet), decoder), shots=1_000_000, seed=1)
        rows.append({"p": p, "profile": float(profile.evaluate(p)), "monte_carlo": check.ler, "low": check.low, "high": check.high})
        print(f"p = {p:g}: profile {rows[-1]['profile']:.4e}, Monte Carlo {check.ler:.4e} [{check.low:.4e}, {check.high:.4e}]", flush=True)
    (output / "validation.json").write_text(json.dumps(rows, indent=1))

    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    profile.plot(np.geomspace(1e-4, 0.02, 101), ax=ax, label="one profile")
    p, ler, low, high = np.array([[row[key] for key in ("p", "monte_carlo", "low", "high")] for row in rows]).T
    ax.errorbar(p, ler, yerr=(ler - low, high - ler), fmt="o", capsize=3, label="Monte Carlo, 95 % interval")
    ax.set_title("Surface code, distance 3, uniform noise")
    ax.legend()
    fig.savefig(output / "surface3-sweep.pdf")


if __name__ == "__main__":
    main()
