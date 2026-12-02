# When Do Quadratic Last Layers Help?
*A Study of Fixed Representations and Classifier Expressivity*

## Overview

This repository contains the code and experiments for our study of quadratic last-layer classifiers.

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

We also evaluate sequential updates of historical quadratic parameters (Frozen vs. Adaptive), along with classical pixel-based classifiers and GDumb.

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
1. **Checkpoint verification:** reproduces the reported results using saved model states
2. **Full reproduction:** runs the experimental pipeline from scratch

**Note:** the main classifier experiments use a 90/10 training/validation split and separate official test set. Pixel-based baselines and Gdumb use a different 64/16/20 split. 

## Authors

Diemid Rybchenko and Mateusz Pyla
