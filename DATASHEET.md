# Datasheet: Black-Box Optimisation (BBO) Capstone Data Set

Written 2026-12-09, at round 10 of the project. The structure follows "Datasheets for Datasets" (Gebru et al.).

## 1. Motivation

**Why was it created?** The data set is the record of a black-box optimisation capstone. Eight unknown objective functions can only be probed by submitting an input vector and receiving a scalar value. It holds the starting observations supplied by the course, plus every query I have submitted and the result it returned.

**What task does it support?**

- Sequential, sample-efficient optimisation of expensive unknown functions. Each round submits one query per function, and the aim is to find the best (lowest, except function 5; see section 2) output with as few evaluations as possible.
- Fitting and comparing surrogate models (Gaussian process, SVM, linear regression, small CNN) and acquisition strategies on very small samples.
- Auditing the optimisation process. Each query in `results/` is stored with its model scores and a plain-English rationale, so every decision can be traced.

**Who created it and who funded it?** The initial observations were provided as part of the capstone. I (Arwel Brown) generated the queries and recorded the results. No funding is associated with the data set.

## 2. Composition

**What does it contain?** Three kinds of file:

| Path | Contents |
| --- | --- |
| `initial_data/function_N/initial_inputs.npy`, `initial_outputs.npy` | Starting observations supplied with the task (`N` = 1 to 8). Inputs are shaped `(n, d)` and outputs `(n,)`. |
| `history/function_N_history.csv` | One row per query I submitted: `iteration, x1 … xd, y`. |
| `results/round_10_queries.csv` | The 8 queries for round 10, with model weights and scores, GP prediction and uncertainty, cross-validated hyperparameters, distance to the nearest past query, and a one-line reading. |

Each instance is an `(x, y)` pair. `x` is a vector in [0, 1]^d (6 decimal places in the CSVs, full float precision in the `.npy` files). `y` is one real-valued objective result. The function identity is the only metadata.

**Size** (as of round 10):

| Function | Dim (d) | Initial obs. | History rows | History rows with `y` | Total labelled obs. | Initial `y` range |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 2 | 10 | 10 | 9 | 19 | -0.0036 to ~0 |
| 2 | 2 | 10 | 10 | 9 | 19 | -0.066 to 0.611 |
| 3 | 3 | 15 | 10 | 9 | 24 | -0.399 to -0.035 |
| 4 | 4 | 30 | 10 | 9 | 39 | -32.63 to -4.03 |
| 5 | 4 | 20 | 10 | 9 | 29 | 0.113 to 1089 |
| 6 | 5 | 20 | 10 | 9 | 29 | -2.571 to -0.714 |
| 7 | 6 | 30 | 10 | 9 | 39 | 0.0027 to 1.365 |
| 8 | 8 | 40 | 10 | 9 | 49 | 5.592 to 9.598 |
| **Total** | | **175** | **80** | **72** | **247** | |

The data set is tiny (about 250 labelled points in total, at most 49 per function), and small relative to the dimensionality. All files together are well under 1 MB.

**Are there gaps or known quality issues?**

- **Pending results.** The iteration-10 row of every history file has a blank `y` because round 10 has been submitted but its results have not yet been returned. The loader in `src/data.py` stops with an error on a blank `y`, so these rows must be filled in before the next run.
- **Suspect placeholder values in iterations 1 and 2.** In all eight functions, the `y` recorded for history iterations 1 and 2 is identical (to 6 decimal places) to that function's best *initial* output. Examples: function 4 has -32.625660 twice, and function 5 has 0.112940 twice. My commit log says outputs were removed from the history early on and later re-populated from emailed results, so these two rows are probably placeholders rather than genuine returned values. This is down to my error - I was not receiving my results emails properly, so I made do with the best output.
- **Objective direction is not uniform.** Most functions are treated as minimisation. Function 5 has values up to 1089 (initial) and 475.7 (history), and is configured as a maximisation problem in `src/config.py` (`MAXIMISE_BY_FUNCTION = {5: True}`). Earlier rounds treated it as minimisation, so the early queries for function 5 were steered in the wrong direction. The README's "Known Issues" section still describes the older behaviour.
- **Duplicates.** Several queries sit at or near previously evaluated points, including exact repeats at the boundary (for example `1.0-1.0-1.0-…` for function 4). `src/data.py` averages repeated observations at identical inputs, so the effective observation count can be lower than the table above.
- **Boundary clustering.** Many history coordinates are exactly 0 or 1 (function 4: 16 of 39; function 6: 14 of 49; function 8: 18 of 79). This may reflect a real boundary optimum or clipping in the gradient-guided candidate step. It is a property of my sampling, not of the underlying functions.
- **Bias.** The history is an adaptive sample, not a random one. Queries concentrate where my models expected improvement, so the data cannot be treated as i.i.d. draws from the functions.
- **Noise.** It is unknown whether the evaluator is noisy. Nothing in the data lets me separate noise from model error.
- **Personal or sensitive data:** none. The data contains only numeric vectors and scalars.

## 3. Collection Process

**How were the initial observations obtained?** They were downloaded as `.npy` files at the start of the project (commit "initial data files downloaded", 2026-09-30). I do not know how the course generated them, and I did not alter them.

**How were queries generated?** One query per function per round, in a weekly cycle. The strategy changed over the rounds:

1. **Baseline** (late Sep to early Oct 2026): establish the evaluation loop and the query format (`0.125000-0.450000-…`, values in [0, 1]).
2. **Gaussian process with expected improvement**, plus linear and logistic regression as trend signals.
3. **SVM**: logistic regression was replaced with an RBF-kernel SVM that classifies the best 30% of observations as "promising".
4. **Hybrid with a CNN surrogate** (current): each round scores 100,000 candidates (70% uniform random, 30% gradient-guided from a small PyTorch CNN), discards any already evaluated, min-max normalises the scores and blends them. The weights are GP expected improvement 0.50, CNN prediction 0.25, SVM probability 0.20 and linear regression 0.05. GP, SVM and CNN hyperparameters are chosen by 4-fold cross-validation each round and refitted on all data. Randomness is seeded (`SEED = 42`, `TUNING_SEED = 2026`).

Each submitted query is appended to the history CSV, and its result is added once it is returned.

**Time frame.** Git history runs from 2026-08-08 (initial commit) to 2026-12-09. Initial data arrived on 2026-09-30, and queries have been submitted roughly weekly since then (10 rounds). A per-round timestamp is not stored in the data files, only in commit history.

**Who collected it?** Me. The evaluator that returned each `y` is external, and I have no access to its internals.

**Ethics and consent:** not applicable. There are no human subjects.

## 4. Preprocessing and Uses

**Transformations applied.**

- The `.npy` and CSV files store raw values. Nothing is normalised on disk.
- `src/data.py` validates that inputs are finite and within [0, 1], checks that shapes agree, merges initial and history data, and averages repeated observations at identical inputs.
- Models apply their own scaling at fit time. Acquisition components are min-max scaled for blending.
- Query formatting rounds inputs to 6 decimal places, so history values are rounded relative to the full-precision `.npy` inputs.
- Objective direction is handled in code (`is_maximised` in `src/config.py`), not by changing stored values.

**Intended uses.**

- Reproducing and auditing my query decisions.
- Teaching and benchmarking small-sample Bayesian-style optimisation and surrogate modelling.
- Studying exploration vs exploitation using the stored per-query explanations.

**Inappropriate uses.**

- **Not a general benchmark.** There are 8 functions, a handful of points each, and an unknown generating process. Conclusions about optimisers should not be generalised from it.
- **Not an i.i.d. sample.** Do not use it to estimate function statistics, train a general-purpose regressor, or measure generalisation error without accounting for the adaptive sampling.
- **Do not trust iterations 1 and 2** without checking them against the original results (see section 2).
- **Do not assume a minimisation direction for every function** (see function 5).
- **Not for real-world decisions.** The functions are anonymous and have no known physical meaning.
- **Not a leaderboard artefact.** The "best so far" values are only meaningful within this project's query budget.

## 5. Distribution and Maintenance

**Where is it available?** In the project's git repository (`black-box-capstone`), a private local repository at the time of writing. Nothing has been published to an external host and there is no DOI. The data is not currently distributed anywhere else.

**Terms of use.** The repository carries an MIT licence (Copyright (c) 2026 arwelbrown), which covers my code and my history and results files. The initial `.npy` files were supplied by the course. I have not confirmed their licence or redistribution terms, so check with the course organisers before sharing them outside the repository.

**Who maintains it?** Arwel Brown (<arwel.brown@hotmail.co.uk>).

**Maintenance plan.**

- History and results files are updated weekly while the capstone runs. After round 10, the next step is to fill in the blank iteration-10 `y` values.
- Per-round query files are saved as `results/round_N_queries.csv`. Only round 10 is committed so far, so rounds 1 to 9 are not recorded with their rationale.
- Planned improvements: version `config.py` alongside each round, so every submission can be reproduced exactly; verify the iteration-1 and 2 outputs; and update the README so it matches the per-function objective direction.
- After the capstone ends, I expect the data set to be frozen and not updated further. There is no erratum or versioning process beyond git history.
