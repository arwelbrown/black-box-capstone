# Black-Box Optimisation Capstone Project

## 1. Project Overview

This project explores **black-box optimisation (BBO)**: the objective functions are unknown and can only be probed by submitting queries. Each query is an input vector and returns an observed objective value, so a model must learn about the function without seeing its internal structure.

The goal is to find high-performing inputs with as few evaluations as possible. This mirrors real problems where evaluations are expensive, such as hyperparameter tuning, experimental design and engineering optimisation.

Eight unknown functions are optimised, with 2 to 8 input dimensions. One query per function is submitted each round, and the project is currently at **round 11**.

### Documentation

- [Datasheet](DATASHEET.md): what the data set contains, how it was collected, known gaps and appropriate uses.
- [Model card](MODEL_CARD.md): the hybrid query-selection approach, how it evolved over ten rounds, its results, assumptions and limitations.

### Repository layout

```text
black-box-capstone/
├── initial_data/function_1 … function_8/   # initial_inputs.npy, initial_outputs.npy
├── history/function_N_history.csv          # one row per submitted query (iteration, x…, y)
├── results/round_N_queries.csv             # per-round queries plus the rationale for each
├── DATASHEET.md                            # data set documentation
├── MODEL_CARD.md                           # approach documentation
├── notebooks/bbo.ipynb
├── src/
│   ├── main.py             # entry point: builds one query per function
│   ├── config.py           # all per-round knobs (round, seeds, weights, budgets)
│   ├── data.py             # loads/validates initial + history data
│   ├── tuning.py           # cross-validated hyperparameter search
│   ├── gaussian_process.py # GP surrogate, expected improvement, posterior mean/std
│   ├── svm_model.py        # "promising region" SVM classifier
│   ├── linear_regression.py
│   ├── acquisition.py      # min-max scaling of component scores
│   ├── clustering.py       # k-means cluster lens: trust-region candidates, cluster explanations
│   └── neural_network/     # CNN surrogate, prediction, gradient-guided candidates
├── test.py                 # earlier single-file version of the pipeline
└── pyproject.toml          # dependencies (Python >= 3.14, managed with uv)
```

## 2. Inputs and Outputs

Inputs are vectors with every value in [0, 1]; the dimension depends on the function. A four-dimensional query is formatted as:

```text
0.125000-0.450000-0.780000-0.230000
```

The evaluator returns one objective value. Initial observations come from the NumPy files; every submitted query and its result are appended to the matching history CSV. `data.py` validates ranges and finiteness, and averages repeated observations at identical inputs.

**Workflow for each round**

1. Record the previous round's returned `y` values in the history files. A blank `y` stops the run with an error naming the file and iteration.
2. Update `ROUND` in `src/config.py`.
3. Run `cd src && python main.py`.
4. Submit the printed queries and add them to the history files with a blank `y`.

## 3. Challenge Objectives

The aim is the best possible result within a limited query budget, with no assumptions about the functions' structure. Minimisation versus maximisation is a single global setting (`MAXIMISE` in `config.py`, currently `False`, so lower is better).

The central tension is exploring unfamiliar regions versus exploiting promising ones, with very few observations relative to the dimensionality.

## 4. Technical Approach

The strategy has evolved over eleven rounds.

- **Stage 1, baseline:** understand the data, the query format and the objective; establish a working evaluation loop.
- **Stage 2, surrogate modelling:** a Gaussian Process (Matérn kernel) with expected improvement (EI), plus linear and logistic regression as trend signals.
- **Stage 3, SVM:** logistic regression replaced by an RBF-kernel SVM that classifies the best 30% of observations as "promising".
- **Stage 4, CNN surrogate, tuning and transparency:**
  - A small 1-D CNN regressor is trained on the observations. It scores candidates directly and also generates **gradient-guided candidates**: steps down the CNN's input gradient from the best observed points.
  - Hyperparameters for the GP, SVM and CNN are chosen by **cross-validation** each round and then refitted on all data.
  - Each query now comes with an explanation (see section 5).

- **Stage 5 (current, round 11), clustering lens:** observations are clustered with k-means (k from 2 to 5, chosen by silhouette score) and the cluster containing the best point guides candidate generation:
  - **Trust region.** If the silhouette is at least 0.30, 30% of the candidate pool is drawn from a box around the best cluster's centroid and best point. The box half-width is a multiple of the cluster's per-dimension spread. It shrinks (x0.7) after a round that improved the best value and grows (x1.3) after one that did not.
  - **New-basin rule.** If the best point sits in a cluster of 5 points or fewer, 50% of the pool is drawn from a tight box on the best point. This ignores the silhouette gate, because a lone, far-away best is evidence in itself. Function 5's round 10 result (2316, a new basin 0.8 to 1.0 from every other cluster) triggers it.
  - **Gating.** When the silhouette is below 0.30 and the best cluster is not small (functions 8, and 7 marginally), no cluster candidates are added and the pipeline is unchanged.
  - **Explanation.** Each query records its cluster, cluster size, distance to that centroid and to the best centroid, k, silhouette score and where the candidate came from (random, gradient, trust region or new basin).
  - The cluster candidates only widen the pool. The weighted GP/CNN/SVM/linear blend still picks the query, so the weights are unchanged.

### Current acquisition function

Each round scores 100,000 candidates, 70% uniform random and 30% gradient-guided, after removing any already evaluated. The scores are min-max normalised and blended:

| Signal | Weight | Role |
| --- | --- | --- |
| GP expected improvement | 0.50 | uncertainty-aware improvement over the best result |
| CNN predicted objective | 0.25 | nonlinear trend; weight is dropped and the rest renormalised if the CNN cannot be fitted |
| SVM promising-region probability | 0.20 | membership of the top 30% of observations |
| Linear regression | 0.05 | global trend |

The SVM probabilities come from `CalibratedClassifierCV(SVC, ensemble=False)` (replacing the deprecated `SVC(probability=True)`), falling back to a sigmoid of the decision function when a class has fewer than 5 samples. The weights, the 30% threshold and the tuning grids are experimental choices, not tuned optima.

## 5. Interpretability

For every query `main.py` prints, and saves to `results/round_N_queries.csv`:

- each model's weight, its score at the chosen point and its contribution to the total;
- the GP's predicted value and uncertainty at the point, next to the best observed value;
- the distance to the nearest past query, with an exploratory or exploitative label (threshold 0.15, hand-picked);
- the selected hyperparameters and cross-validation scores;
- a one-line plain-English summary.

All randomness is seeded from `config.py`. The CNN uses PyTorch and may not be bit-for-bit reproducible across machines.

## 6. Progress So Far

Best observed value per function, including initial data and history through round 10 (function 5 is maximised, the others minimised). Round 11 queries are generated and awaiting results.

| Function | Dim | Initial best | Best after round 10 |
| --- | --- | --- | --- |
| 1 | 2 | -0.0036 | -0.0036 (no improvement) |
| 2 | 2 | -0.0656 | -0.0999 |
| 3 | 3 | -0.3989 | -0.4554 |
| 4 | 4 | -32.63 | -55.83 |
| 5 | 4 | 1088.86 (maximised) | 2315.87 (new best in round 10) |
| 6 | 5 | -2.571 | -3.424 |
| 7 | 6 | 0.0027 | 0.0002 |
| 8 | 8 | 5.592 | 3.790 |

## 7. Known Issues and Assumptions

- **Objective direction is per function.** `MAXIMISE_BY_FUNCTION` sets function 5 to maximise; every other function minimises. This should still be confirmed against the task definition, since function 5's values (up to 2316) only make sense as a maximisation.
- **Clusters are weak in higher dimensions.** Silhouette scores for functions 4 to 8 are 0.2 to 0.4 with 30 to 50 points, so the clusters are descriptive rather than decisive. The trust-region step is gated for that reason, and the gate (0.30), box widths and fractions are hand-picked.
- **Boundary clustering.** Functions 4, 6 and 8 have many coordinates at exactly 0 or 1. This is either a genuine boundary optimum or a side effect of clipping in the gradient candidates.
- **Few observations, many dimensions.** The CNN and cross-validation scores are noisy at this sample size, yet the CNN carries 25% of the weight and generates 30% of candidates.
- **Shared GP length-scale** across dimensions assumes similar smoothness in every direction.
- **`EXPECTED_OBSERVATIONS` in `config.py`** is a single value (19) although initial sample sizes differ per function (10 to 40), so the warning is only meaningful for some functions.

## 8. Future Development

- Compare the full hybrid against the GP-only approach on past rounds, to test whether the CNN and SVM actually help.
- Learn or adapt acquisition weights from how well each model predicted past queries, rather than fixing them by hand.
- Allow a per-function objective direction.
- Test alternative promising-class thresholds and exploration margins (`EI_XI`).
- Version `config.py` alongside each round's results so every submission can be reproduced exactly.
