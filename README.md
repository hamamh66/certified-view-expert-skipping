# Certified view and expert skipping in quantized one-vs-one ensembles

Code and results for exact early termination in an ensemble of three pairwise experts. Each expert is a late-fusion
network with 4-bit weights and 8-bit activations, deployed as an integer-only program; one convolutional tower is
applied to each of three views of the input.

Two certificates decide when work can stop without changing the output:

- **View certificate.** Interval bounds over the integer operators enclose the score difference of an expert whose
  views are not all computed. The vote is fixed when the interval lies on one side of the tie rule.
- **Vote certificate.** The class-or-review output is emitted when every completion of the uncertified votes gives the
  same result.

Any schedule built on these certificates returns the output of full integer evaluation for every input. The
experiments measure how much computation this saves on CIFAR-10, with a certification-aware training objective, a
matched fine-tuning control and a sweep of the certification weight over three training seeds.

## Contents

| Path | Content |
|---|---|
| `notebooks/primary_experiment.ipynb` | Two class triples, two fusion rules (concatenation, additive), standard, matched and certification-aware arms |
| `notebooks/weight_sweep.ipynb` | Additive fusion, certification weights 0.05, 0.1, 0.25 and 0.5, three training seeds, development-split selection |
| `scripts/weight_sweep.py` | The sweep as a batch script for a GPU cluster |
| `results/primary_results.json` | Per-configuration results of the primary experiment |
| `results/weight_sweep_summary.csv` | Summary of the weight sweep |
| `results/*.png` | Cost figures |

## Running

The notebooks run on Google Colab with a GPU. CIFAR-10 is downloaded by `torchvision`. Requirements: Python 3.11,
PyTorch, torchvision, NumPy, pandas, matplotlib. Seeds, splits, cost model and decision criteria are fixed in the
first code cell of each notebook. Every certified vote and every emitted output is checked against direct integer
evaluation during the run.

## Cost model

Cost is counted in multiply–accumulate operations of a serial engine. Control, comparisons and memory traffic are not
charged.

## Licence

MIT. See `LICENSE`.
