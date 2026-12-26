# Magic state cultivation

Circuits of Craig Gidney, Noah Shutty and Cody Jones, "Magic state cultivation: growing T states as cheap as CNOT gates",
[arXiv:2409.17595](https://arxiv.org/abs/2409.17595), from their data on Zenodo,
[10.5281/zenodo.13777072](https://doi.org/10.5281/zenodo.13777072), under the licence
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only the names of the files are new: how the state is injected, the distance of the
color code, and the strength of the uniform depolarizing noise. S gates are used in place of T gates.

`counts.csv` has the number of shots that the authors have sampled for each circuit, how many of them no detector discarded, how many of these had a logical error, and the
seconds that this took, summed over all cores. ScaLERQEC adds up the probabilities of all faults instead:

```python
import stim
from scalerqec import logical_error_rate

circuit = stim.Circuit.from_file("stimprograms/cultivation/unitary_d3_p0.001.stim")
print(logical_error_rate(circuit, postselect=range(circuit.num_detectors)))
```

| circuit | sampled by the authors | core seconds | exact | errors that this predicts |
|---|---|---|---|---|
| bell_d3_p0.0005 | 1008 errors in 20,516,865,759 kept shots: 4.91e-8 | 6,259 | 4.8930e-8 in 0.1 s | 1004 |
| bell_d3_p0.001 | 1155 in 2,946,273,442: 3.92e-7 | 1,179 | 3.9921e-7 in 0.1 s | 1176 |
| bell_d3_p0.002 | 1000 in 307,318,877: 3.25e-6 | 182 | 3.3249e-6 in 0.1 s | 1022 |
| teleport_d3_p0.0005 | 1017 in 13,977,345,247: 7.28e-8 | 6,213 | 7.1685e-8 in 0.1 s | 1002 |
| teleport_d3_p0.001 | 1043 in 1,800,795,754: 5.79e-7 | 983 | 5.8367e-7 in 0.1 s | 1051 |
| teleport_d3_p0.002 | 1000 in 207,893,565: 4.81e-6 | 212 | 4.8411e-6 in 0.1 s | 1006 |
| unitary_d3_p0.0005 | 1026 in 25,646,926,717: 4.00e-8 | 8,165 | 4.1256e-8 in 0.1 s | 1058 |
| unitary_d3_p0.001 | 1029 in 3,006,229,654: 3.42e-7 | 1,202 | 3.4166e-7 in 0.1 s | 1027 |
| unitary_d3_p0.002 | 1000 in 351,415,893: 2.85e-6 | 239 | 2.9326e-6 in 0.1 s | 1031 |
| unitary_d5_p0.0005 | 0 in 379,188,308,301 | 868,813 | 9.4249e-12 in 27 s | 4 |
| unitary_d5_p0.001 | 50 in 143,962,902,536: 3.47e-10 | 961,122 | 3.0804e-10 in 31 s | 44 |
| unitary_d5_p0.002 | 263 in 20,830,759,097: 1.26e-8 | 1,197,787 | 1.0588e-8 in 29 s | 221 |

The circuits of distance 5 take 2 GB of memory and 8 cores; ask for them with `method="exact"`. With real T gates instead of S gates the rates are
higher: see [arXiv:2609.18922](https://arxiv.org/abs/2609.18922).

## With real T gates

`unitary_t_d3_p0.001.stim` and `unitary_t_d5_p0.001.stim` are the same protocol with T gates, from [SOFT](https://github.com/haoliri0/SOFT) (Riling Li et al.,
[arXiv:2512.23037](https://arxiv.org/abs/2512.23037)), in the form of [clifft-paper](https://github.com/unitaryfoundation/clifft-paper) (Bradley Chase and Farrokh Labib,
[arXiv:2604.27058](https://arxiv.org/abs/2604.27058)), both under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). The first line of each file says
what is changed. Stim cannot read T gates, ScaLERQEC can:

```python
from scalerqec import logical_error_rate

print(logical_error_rate("stimprograms/cultivation/unitary_t_d3_p0.001.stim", postselect=range(20)))
```

The last column has the exact values of [arXiv:2609.18922](https://arxiv.org/abs/2609.18922), which were found in another way.

| circuit | ScaLERQEC | kept | time | published |
|---|---|---|---|---|
| unitary_t_d3_p0.001 | 8.9827e-7, 95 % interval [8.9826e-7, 8.9833e-7] | 68.678 % | 33 s | 8.98279e-7, 68.678 % |
| unitary_t_d5_p0.001 | 3.33e-9, 95 % interval [3.29e-9, 4.26e-9] | 14.396 % | 58 s | 3.32843e-9, 14.396 % |

For the distance 5 it takes 8 cores (`workers=8`). So with T gates the state of distance 5 is ten times worse than S gates in their place suggest: 3.3e-9, not 3.1e-10.
