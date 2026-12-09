# Model Card: Hybrid Surrogate-Based Query Selector for Black-Box Optimisation

Written 2026-12-09, at round 10. It is a companion to `DATASHEET.md`.

## 1. Overview

| | |
| --- | --- |
| **Name** | BBO Capstone hybrid acquisition pipeline (`src/main.py`) |
| **Type** | Sequential, surrogate-assisted black-box optimiser. It is not one trained model: an ensemble of four small models is blended into a single acquisition score used to pick the next query. |
| **Components** | Gaussian process (Matérn kernel) with expected improvement; RBF-kernel SVM "promising region" classifier; linear regression trend; small 1-D CNN regressor (PyTorch) that also generates gradient-guided candidates |
| **Version** | Stage 4, as used for round 10 (git `077f364`, 2026-12-09). Earlier stages are described in section 3. The code is not tagged, so the commit hash is the version. |
| **Stack** | Python 3.14, NumPy, scikit-learn, PyTorch, managed with `uv` (`pyproject.toml`, `uv.lock`) |
| **Author / contact** | Arwel Brown |
| **Licence** | MIT (see `LICENSE`) |

**Inputs and outputs.** Observed `(x, y)` pairs from `initial_data/` and `history/` go in. Out comes one query per function, a vector in [0, 1]^d formatted like `0.125000-0.450000-0.780000`, along with an explanation saved to `results/round_N_queries.csv`.

## 2. Intended Use

**Suitable for:**
- Expensive, low-budget optimisation where only a few dozen evaluations are available and one query is submitted per round. Examples are hyperparameter tuning, experimental design and engineering parameter search.
- Low to moderate dimension (this project used 2 to 8) with inputs that can be scaled to [0, 1].
- Settings where each decision must be explainable after the fact.
- Teaching and experimenting with exploration vs exploitation, and with comparing surrogates on tiny data sets.

**Should be avoided for:**
- High-dimensional problems (tens of dimensions or more). The GP and the 100,000-point random candidate search degrade quickly, and the CNN has too little data.
- Cheap, parallel or batch evaluation. The pipeline picks one point per round and has no batch or diversity handling.
- Discrete, categorical, constrained or noisy-evaluation settings. It assumes a continuous box and has no explicit noise or constraint model.
- Safety-critical or high-stakes decisions. Nothing here carries guarantees, and the fixed blending weights are untuned.
- Problems where the objective direction is unknown. The direction is set by hand (see section 5).
- Claims about the superiority of the hybrid over simpler optimisers. I have not run that comparison.

## 3. Details: Strategy Across the Ten Rounds

One query per function (8 functions) was submitted in each round. Dates below are commit dates, since the data files carry no timestamps. The approach grew in stages, and rounds do not map one-to-one to stages.

| Stage | Approx. date | What changed |
| --- | --- | --- |
| **1. Baseline** | late Sep to early Oct 2026 | Set up a `uv` project, loaded the initial data, defined the query format and generated the first queries. Early history values were entered later from results emailed to me (see `DATASHEET.md` for caveats on iterations 1 and 2). |
| **2. Surrogate modelling** | early Oct | Added a Gaussian process with expected improvement (EI), plus linear and logistic regression as trend and "good region" signals. |
| **3. SVM** | mid Oct | Replaced logistic regression with an RBF-kernel SVM trained to classify the best 30% of observations as "promising". |
| **4a. Neural network** | late Oct to early Nov | Added a neural surrogate, first a small MLP and later a PyTorch predictor with a gradient-based candidate step. Queries improved noticeably at this point (commit note: "Finally some actual good query propositions"). |
| **4b. Refactor** | Nov to early Dec | Split the single script into modules under `src/` (`data`, `gaussian_process`, `svm_model`, `linear_regression`, `acquisition`, `neural_network/`, `tuning`, `config`) and moved all per-round settings into `config.py`. |
| **4c. Tuning and transparency** | 9 Dec | Added cross-validated hyperparameter search per round, seeded randomness, per-function objective direction, calibrated SVM probabilities and a written rationale for every query. |

**Current acquisition (round 10).** For each function:
1. Load initial and history data, validate it, and average duplicate inputs.
2. Tune the GP (length-scale, noise, Matérn ν), the SVM (C, γ) and the CNN (learning rate, weight decay, hidden size) with 4-fold cross-validation over small grids (12, 12 and 4 trials), then refit on all data.
3. Build 100,000 candidates, 70% uniform random and 30% gradient-guided. The gradient candidates are 30 steps of size 0.03 down the CNN's input gradient, starting from the best observed points. Drop candidates that have already been evaluated.
4. Min-max scale each component's score across the candidates and blend them: GP expected improvement 0.50, CNN predicted objective 0.25, SVM promising-region probability 0.20, linear regression 0.05. If the CNN cannot be fitted, its weight is dropped and the rest renormalised.
5. Submit the top-scoring candidate, with its explanation.

The weights, the 30% "promising" threshold, the 0.15 exploratory/exploitative distance threshold and the tuning grids are my judgement calls, not tuned optima. The README's "Known issues" and "Future development" sections list the planned follow-ups.

## 4. Performance

**Metrics.**
- **Primary: best observed objective value per function**, compared with the best of the initial data. This is the only measure of success that matters here.
- **Improvement over initial best**, which is just the difference between the two.
- **Surrogate quality (diagnostic only)**: cross-validated MSE for the GP and the CNN, and balanced accuracy for the SVM. These were computed on a handful of points, so they are noisy.
- **Per-query diagnostics**: distance to the nearest past query (exploratory vs exploitative), and the GP's predicted mean and uncertainty compared with the best result so far.

There is no regret curve or comparison against a random-search baseline, because the true optima are unknown and each function has a single run.

**Results through round 9** (round 10 results not yet returned). Lower is better except for function 5, which `config.py` treats as maximise:

| Function | Dim | Initial best | Best after round 9 | Rounds that improved the best | Note |
| --- | --- | --- | --- | --- | --- |
| 1 | 2 | -0.0036 | -0.0036 | 0 | No improvement |
| 2 | 2 | -0.0656 | -0.0999 | 1 | |
| 3 | 3 | -0.3989 | -0.4554 | 3 | |
| 4 | 4 | -32.63 | -55.83 | 5 | Largest gain, about 71% lower |
| 5 | 4 | 1088.9 (max) | 1088.9 (max) | 0 | History peaks at 475.7; see below |
| 6 | 5 | -2.571 | -3.424 | 4 | |
| 7 | 6 | 0.0027 | 0.0003 | 3 | About 87% lower |
| 8 | 8 | 5.592 | 3.928 | 6 | Most consistent progress |

Counts of improving rounds treat iterations 1 and 2 as returned. Those two values look like placeholders (see `DATASHEET.md`), so they are not counted as real evidence.

**Reading the results.**
- Six of eight functions improved, and the progress is greatest on higher-dimensional functions 4, 6 and 8. For function 4 the improvement came from queries moving to the corner of the box (`1-1-1-1`).
- **Function 1 did not improve** in nine rounds and **function 5 did not improve under either direction**. The README's progress table still reports function 5 as a minimisation problem (best 0.1129). That table is out of date, and the direction question is open (section 5).
- **Surrogate fit (round 10 cross-validation):**

| Function | GP CV MSE | CNN CV MSE | SVM balanced acc. | Round 10 query is |
| --- | --- | --- | --- | --- |
| 1 | 5.7e-05 | 4.1e-05 | 0.92 | exploitative |
| 2 | 0.036 | 0.027 | 0.81 | exploitative |
| 3 | 0.0078 | 0.0071 | 0.91 | exploitative |
| 4 | 7.1 | 4.0 | 0.98 | exploitative |
| 5 | 3.5e+04 | 2.5e+04 | 0.63 | exploitative |
| 6 | 0.056 | 0.107 | 0.95 | exploratory |
| 7 | 0.069 | 0.060 | 0.81 | exploratory |
| 8 | 0.25 | 0.611 | 0.90 | exploratory |

  MSE is in each function's own units, so it cannot be compared across rows. Function 5 has by far the worst fit (SVM accuracy 0.63), consistent with its wide value range and with doubts about its objective direction.

**Not measured.** Whether the CNN and SVM add value over a GP alone. This ablation is listed as future work, so the hybrid's benefit is unproven.

## 5. Assumptions and Limitations

**Assumptions.**
- The functions are smooth enough for a stationary GP with a single shared length-scale across dimensions to be a useful model.
- Evaluations are noise-free or nearly so (GP noise grid is 1e-6 to 1e-3).
- Observations of the objective are comparable across rounds (the evaluator does not drift).
- The optimum may lie anywhere in [0, 1]^d, including its boundary.
- A random-plus-gradient candidate set of 100,000 points covers the space well enough, even at d = 8.
- The "promising region" is the best 30% of observations, and the distance threshold of 0.15 separates exploration from exploitation.
- The objective direction for each function is known. I set it from my understanding of the task, and a wrong choice directly sends queries the wrong way.

**Constraints and failure modes.**
- **Tiny data.** 19 to 49 observations per function. Cross-validation scores are noisy, and tuning on them can overfit. The CNN carries 25% of the weight and generates 30% of the candidates despite this.
- **Premature exploitation.** Five of the eight round 10 queries are exploitative (nearest past query is 0.003 to 0.12 away), and function 4's is only 0.003 away. This can stall progress, as in function 1.
- **Boundary clustering.** Many queries sit exactly at 0 or 1, for example function 4's `1-1-1-1`. This could be a real boundary optimum, or an artefact of clipping in the gradient step. I have not tested which.
- **Wrong objective direction.** Function 5 was treated as minimisation in early rounds, so those queries may have been misdirected. The current config fixes this going forward only.
- **Heavy-tailed outputs.** Function 5's range (0.11 to 1089) is badly suited to an untransformed GP and min-max scaled blending.
- **Fixed, untuned blend.** Weights are not adapted to how well each model has predicted past queries.
- **Dimension.** Random search in 8 dimensions with 100,000 candidates is sparse, and function 8's round 10 query is the least well supported.
- **Reproducibility limits.** Seeds are fixed, but PyTorch may not be bit-for-bit reproducible across machines. Earlier rounds used earlier code and settings that were not versioned, so past queries cannot all be regenerated exactly.
- **Data quality.** The iteration 1 and 2 outputs are unverified (see `DATASHEET.md`).
- **Single run, no baseline.** Results come from one trajectory per function, with no repeated trials or random-search comparison, so luck cannot be separated from skill.

## 6. Ethical Considerations

The functions are anonymous and numeric, and there is no personal data or direct human impact. The ethical questions here are about how the method would behave if reused on real problems.

**How transparency supports reproducibility.**
- All per-round settings (round, seeds, weights, thresholds, budgets, objective direction) live in one file, `src/config.py`, and every random source is seeded.
- Every query file records each model's weight, score and contribution, the GP's predicted value and uncertainty, the selected hyperparameters with their cross-validation scores, and a plain-English reading. Anyone can see why a point was chosen, not just what it was.
- Initial data, history and results are plain files under version control, so the sequence of decisions can be replayed from git.
- Known weaknesses (direction question, boundary clustering, stale README table, untuned weights) are written down rather than hidden.

**How transparency supports real-world adaptation.**
- In an actual deployment, a domain expert could read an explanation such as "exploitative, driven by GP expected improvement" and decide whether to trust, override or constrain a suggested query before spending an expensive evaluation.
- The per-function direction setting, the weights and the thresholds are explicit levers for adapting the approach to a new problem. They are not buried in code.
- Logged uncertainty (GP standard deviation, distance to past queries) shows when the model is extrapolating, which is where real-world risk is highest.

**Honest caveats.**
- Explanations describe the scoring, not the underlying function. A confident-looking rationale can still sit on a poor surrogate (function 5's SVM accuracy is 0.63).
- Transparency is incomplete while earlier rounds' settings and rationales were not saved. Only round 10 has a per-query explanation file, and the code for earlier rounds differed.
- If applied to real physical, medical, financial or safety-relevant systems, the optimiser should be treated as a suggestion engine. Its queries should be bounded by safe operating ranges and reviewed by a person, since a purely score-driven search will happily push to the edge of the allowed range (as it did at the box boundary for functions 4, 6 and 8).
- Fixed, unvalidated weights can quietly encode my biases about which model to trust. Reporting them is a first step, but a proper evaluation against baselines is needed before relying on them.
