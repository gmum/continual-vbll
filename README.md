<h1 align="center">When Do Quadratic Last Layers Help?</h1>

<div align="center">

<a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
<a href="https://arxiv.org/abs/2612.04021"><img src="https://img.shields.io/badge/arXiv-2612.04021-b31b1b.svg" alt="arXiv"></a>

</div>


We ask a simple question: **when does a quadratic classifier improve over a linear one, and how does this depend on the representation it receives?**

Our starting point was a class-incremental learning setup with a frozen encoder and a Variational Bayesian Last Layer (VBLL). We extended the new classifier with class-specific quadratic terms and examined whether the additional flexibility improves classification.

## Experimental Setup

We evaluate three classifiers:

- **Linear VBLL** - a variational Bayesian linear head
- **Quadratic MAP** - a quadratic head trained with regularized cross-entropy
- **Quadratic VBLL** - a quadratic extension of VBLL

We compare them using two frozen LeNet-5 representations:

- **Encoder A:** trained only on the first two classes
- **Encoder B:** trained jointly on all classes

Experiments use Fashion-MNIST and EMNIST Letters datasets.

We also evaluate sequential updates of historical quadratic parameters (Frozen vs. Adaptive).

## Main Findings

On Fashion-MNIST, using the 10% validation split:

| Encoder | Linear VBLL | Quadratic VBLL | Gain|
|---|---:|---:|---:|
|A - first two classes | 77.47% | 79.07% | +1.59 pp |
|B - all classes | 88.97% | 89.01% | +0.03 pp |

Quadratic classifiers provide a clear improvement on the first-task representation, but almost none on the jointly trained representation.

We also found that:
- Quadratic MAP and VBLL achieve nearly identical classification accuracy.
- Updating historical quadratic parameters improves over freezing them in our full-rehearsal setting, but joint fitting remains stronger.
- The way the encoder is trained can matter more than the added complexity of the final layer.

## Reproducibility

The repository includes two complementary notebooks:
1. **Checkpoint verification:** rescores the saved encoder-A and encoder-B heads in `quadvbll/results/`
2. **Full reproduction:** trains the task-0 encoder and fits the last-layer rules from scratch

Encoder checkpoints are stored in the [release](https://github.com/gmum/continual-vbll/releases/tag/v1.0.0). Unpack the archives into quadvbll/results/ before running the checkpoint notebook.

Both use a 90/10 training/validation split and a separate official test set. Pixel-based methods use a 64/16/20 train/validation/test split. They are not included in this repository: they only check when a quadratic head is applicable, which is not the main point of the paper. 

## Authors

Diemid Rybchenko and Mateusz Pyla
