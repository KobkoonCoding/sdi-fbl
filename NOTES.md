# Notes on the experiments

## Tables and figures from the stored results

```bash
python code/make_outputs.py results rebuilt
```

This takes less than one minute. The tables and `numbers.json` are identical to those in `generated/`. The PDF files contain a creation date, so compare them by eye.

| Paper | File |
| --- | --- |
| Table 1, Table 2, Table 3 | `generated/tab_example.tex`, `generated/tab_applications.tex`, `generated/tab_ablation.tex` |
| Figure 1, Figure 2 | `generated/fig_example.pdf`, `generated/fig_applications.pdf` |
| Numbers in the text | `generated/numbers.json` and `results/` |
| Parameters | the default values in `code/methods.py`, and `GAMMA0` in `code/run.py` |

## Running the experiments again

```bash
python code/run.py 8 new_results
```

All runs need a little more than one core hour. The stored runs took 2 minutes with 30 processes. Set `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and `MKL_NUM_THREADS=1` before the start.

**Rounding errors.** The number of products depends on rounding errors, mainly in the classification problems. We repeated the runs of SDI-FBL, FISTA with restart and the method of Lu and Mei on the 30 folds with a second computer (Windows, another BLAS library). The medians in Table 2 changed by at most 6 percent. On single folds, the number of products of SDI-FBL changed by a factor between 0.82 and 1.38. SDI-FBL needed the fewest products on all 30 folds for both gaps on both computers.

One instance: `python code/check_one.py results`. Tests: `cd code && python -m pytest -q test_methods.py`.

## Further results

These results are on **other instances** than those of the paper: seeds 110 to 119 of the example, the split with seed 101 of the classification data, and six parts of two photographs of scikit-image. They are stored in `results/further.json` and `results/scaling.json`. `python code/further.py 8 new_further.json` computes the times and the version with alpha_n = 1 again.

### Computing times

The paper counts products with the matrix and its adjoint. The computing time also contains the values of F and the operations with vectors. Median time in milliseconds to reach the relative gaps 1e-3 / 1e-6, one core per run (AMD EPYC 7742), smallest time of five runs. A dash means that at least half of the runs did not reach the gap.

| Method | Example, 0.9 | Example, 0.97 | Breast cancer | Diabetes | Liver | Deblurring |
| --- | --- | --- | --- | --- | --- | --- |
| SDI-FBL | 2.0 / 5.1 | 3.0 / 11.7 | 41.3 / 89.7 | 15.1 / 35.5 | 93.5 / 190.2 | 142.9 / 398.2 |
| SDI-FBL with alpha_n = 1 | 2.5 / 6.2 | 4.3 / 17.6 | 59.2 / 133.4 | 32.7 / 74.3 | 175.3 / 351.5 | 127.2 / 453.8 |
| FISTA with restart | 2.2 / 4.5 | 3.6 / 13.6 | 86.0 / 243.2 | 33.0 / 106.9 | 226.4 / - | 122.1 / 380.1 |
| adaPGM | 4.0 / 15.2 | 8.6 / 111.5 | - / - | - / - | - / - | 200.4 / 1100.6 |
| Lu and Mei | 3.7 / 16.8 | 8.8 / 34.6 | 124.3 / - | 47.3 / - | 181.1 / - | 193.1 / - |
| Method 3 | 8.3 / 42.5 | 21.0 / 354.9 | - / - | - / - | - / - | 604.8 / 4280.0 |

An iteration of SDI-FBL takes about 1.3 to 1.7 times as long as an iteration of FISTA with restart. In the classification problems, SDI-FBL needs the least time. FISTA with restart needs less time for the gap 1e-6 in the first size of the example and for both gaps in the deblurring problems.

### Other versions

Products relative to SDI-FBL, geometric mean over the instances and the gaps 1e-3 and 1e-6. A gap that was not reached counts as twice the budget.

| Version | Example, 0.9 | Example, 0.97 | Breast cancer | Diabetes | Liver | Deblurring | All |
| --- | --- | --- | --- | --- | --- | --- | --- |
| alpha_n = 1 and beta_bar = 1 | 0.95 | 0.96 | 0.82 | 1.04 | 0.95 | 1.19 | 0.98 |
| without the second inertial term | 9.35 | 18.50 | 18.28 | 18.29 | 9.70 | 12.44 | 13.82 |
| without the first inertial term | 1.53 | 1.35 | 2.30 | 2.42 | 3.06 | 1.53 | 1.95 |
| a rejected inertial step is dropped, not shortened | 1.01 | 1.01 | 14.65 | 1.00 | 6.03 | 0.95 | 2.10 |
| FISTA with restart | 1.57 | 1.62 | 3.66 | 3.13 | 4.33 | 1.18 | 2.30 |
| FISTA with restart, inertial parameter adapted to the step size | 1.77 | 1.76 | 3.90 | 3.38 | 4.90 | 1.40 | 2.56 |

With the fixed step alpha_n = 1, the method needs about the same number of products. The rule for alpha_n has two other effects. The linesearch accepts the first trial step size in almost all iterations: it needs 1.00 to 1.04 trials per iteration instead of up to 9.3 with alpha_n = 1. And the method does not depend on the scaling of the problem, as the next table shows.

### Scaling

Number of products for the gap 1e-6 if F is multiplied by 0.01 / by 100, relative to the number for F (geometric mean, a gap that was not reached counts as twice the budget).

| Method | Example, 0.9 | Example, 0.97 | Breast cancer | Diabetes | Liver | Deblurring |
| --- | --- | --- | --- | --- | --- | --- |
| SDI-FBL | 1.01 / 1.01 | 0.99 / 0.98 | 1.05 / 1.01 | 1.05 / 1.03 | 1.01 / 1.05 | 1.05 / 0.96 |
| SDI-FBL with alpha_n = 1 | 1.15 / 2.05 | 1.07 / 1.70 | 2.11 / 1.19 | 1.41 / 5.31 | 1.57 / 1.82 | 25.37 / 0.76 |
| FISTA with restart | 1.04 / 1.10 | 0.99 / 1.01 | 0.99 / 0.99 | 0.99 / 1.00 | 1.00 / 1.00 | 1.26 / 1.05 |

### Choice of the parameters

The parameters of SDI-FBL were chosen on 52 instances that are not in the paper: seeds 100 to 109 of the example, the split with seed 100 of the classification data, and the two photographs in the size 224 x 224. The table contains all versions that were compared. The entries are products relative to the chosen version, geometric mean over the instances and the gaps 1e-3 and 1e-6 (`results/choice.json`). The bound for the inertial steps was larger at that time. It did not change any run on the instances of `further.json`.

| Version | Example, 0.9 | Example, 0.97 | Breast cancer | Diabetes | Liver | Deblurring | All |
| --- | --- | --- | --- | --- | --- | --- | --- |
| chosen | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| tau: 1, 1/2, 1/4, ... as long as F decreases | 1.00 | 1.01 | 1.04 | 1.01 | 0.98 | 1.01 | 1.01 |
| beta_bar = 0.1 (tau as in the line before) | 0.98 | 0.98 | 1.76 | 1.46 | 1.91 | 1.06 | 1.31 |
| beta_bar = 1 | 1.00 | 0.95 | 2.02 | 1.42 | 1.91 | 1.19 | 1.35 |
| beta_bar = 0.1 | 0.98 | 0.99 | 2.09 | 1.53 | 2.23 | 1.07 | 1.40 |
| beta_bar = 0.1, rho = 2 | 0.99 | 0.97 | 1.64 | 1.38 | 1.58 | 1.05 | 1.24 |
| beta_bar = 0.1, sigma = 0.5 | 0.98 | 0.98 | 1.85 | 1.42 | 1.89 | 1.06 | 1.31 |
| beta_bar = 0.1, test against an average of earlier values of F | 0.98 | 0.97 | 2.14 | 1.55 | 2.07 | 1.02 | 1.37 |
| beta_bar = 0.1, rejected inertial step dropped | 0.98 | 1.01 | 13.09 | 2.66 | 10.08 | 1.27 | 2.76 |
| beta_bar = 0.1, mu_n = 0 | 7.94 | 13.24 | 18.75 | 26.00 | 10.08 | 4.60 | 11.55 |
| beta_bar = 0.1, theta_n = 0 | 1.48 | 1.34 | 3.36 | 2.69 | 4.70 | 1.45 | 2.23 |
| alpha_n = 1, beta_bar = 1 | 0.97 | 0.99 | 0.78 | 1.02 | 0.92 | 1.10 | 0.96 |
| FISTA parameters, mu_n = theta_n/2, beta_bar = 1 | 1.49 | 1.35 | 2.81 | 2.93 | 3.35 | 1.11 | 1.99 |
| FISTA parameters, mu_n = 0, beta_bar = 1 | 1.47 | 1.37 | 3.19 | 2.90 | 3.23 | 1.41 | 2.10 |
| FISTA parameters adapted to the step, mu_n = theta_n/2, beta_bar = 1 | 1.63 | 1.34 | 2.89 | 3.00 | 3.37 | 1.06 | 2.02 |
| FISTA parameters, mu_n = theta_n/2, average test | 1.77 | 1.45 | 3.41 | 3.11 | 3.90 | 1.02 | 2.18 |
| FISTA parameters, mu_n = theta_n/2, step dropped | 1.36 | 1.37 | 3.19 | 3.14 | 3.78 | 1.14 | 2.08 |
| FISTA parameters, mu_n = theta_n/2, beta_bar = 0.1 | 1.47 | 1.26 | 6.37 | 4.35 | 9.22 | 1.25 | 2.90 |
| FISTA parameters, mu_n = 0, beta_bar = 0.1 | 1.45 | 1.33 | 3.17 | 2.87 | 3.26 | 1.46 | 2.09 |

The first step size of the method of Lu and Mei was the best of 0.001, 0.01, 0.1, 1 and 10 on five instances of each kind. FISTA with backtracking and without restart and Method 2 of Bello Cruz and Nghia needed more products than FISTA with restart for both gaps on all six kinds of problems.

## Files

| File | Content |
| --- | --- |
| `code/methods.py` | SDI-FBL (Algorithm 1) and the compared methods, with the sources of the parameters |
| `code/problems.py` | the three classes of problems with gradients, proximal operators and duality gaps |
| `code/run.py`, `code/make_outputs.py` | all runs of the paper; tables, figures and numbers |
| `code/further.py`, `code/check_one.py`, `code/test_methods.py` | further results; check of one instance; tests |
| `code/data/` | the data below; `python code/prepare_data.py <folder>` writes the csv files from the files of the UCI repository |
| `results/<instance>__<method>.npz` | one file per run: `products`, `F`, `step`, number of values of f (`values`), last iterate (`x`) and its `quality`: distance to the solution (example), test accuracy in percent (classification) or PSNR in dB (deblurring) |
| `results/reference.json` | min F of every instance with a duality gap (`error`) |
| names of the instances | `l2_<seed>` (example, gamma = 0.9), `l2hard_<seed>` (gamma = 0.97), `exp_<data set>_<fold>_<seed of the split>` with `wdbc` (breast cancer), `diabetes` and `ilpd` (liver), `deblur_<image>` |

## Data

| Data | Source | License |
| --- | --- | --- |
| Breast Cancer Wisconsin (Diagnostic) | UCI Machine Learning Repository, https://doi.org/10.24432/C5DW2B | CC BY 4.0 |
| Early Stage Diabetes Risk Prediction | UCI Machine Learning Repository, https://doi.org/10.24432/C5VG8H | CC BY 4.0 |
| ILPD (Indian Liver Patient Dataset) | UCI Machine Learning Repository, https://doi.org/10.24432/C5D02C | CC BY 4.0 |
| Eight chest X-ray images (test images 0, 1, 2, 3, 4, 5, 9 and 19 of PneumoniaMNIST, 224 x 224) | MedMNIST+, https://doi.org/10.5281/zenodo.10519652; original images: Kermany et al., https://doi.org/10.17632/rscbjbr9sj.3 | CC BY 4.0 |

Creators of the UCI data sets: W. Wolberg, O. Mangasarian, N. Street and W. Street (Breast Cancer); the contributors of the Early Stage Diabetes data set, named on its page; B. Ramana and N. Venkateswarlu (ILPD). The images in `results/` (last iterates of the deblurring runs) are derived from the chest X-ray images and keep their license.

The csv files hold the same values as the files of the repository. The label is the first column, words are coded by 0 and 1, and four samples of ILPD with a missing value are removed.

## Hardware

The stored results were computed with one core per run of an AMD EPYC 7742 processor (Linux, Python 3.12).
