# DA-QR simulation studies

Simulation code for *Bayesian Decision-Analytic Quantile Regression for Longitudinal Associations between Air Pollution and Academic Achievement*.

This repository contains two simulation studies:

- [Section 1](#section-1-previous-simulation-study): comparison of multiple types of estimators, incl. DA-QR. See below for details.
- [Section 2](#section-2-comparison-with-gupta-et-al): comparison of DA-QR with Gupta et al.
  
## Section 1: Comparison of multiple types of estimators.
This repository contains the code used for the simulation study in the aforementioned paper. I would like to thank Dr. Joe Feldman for his invitation to this project. 

`pm2_5.R` compares four methods for estimating student-specific outcome quantiles across grades. The script generates synthetic data with one random intercept per student and grade-specific effects on the mean and residual variance. Because the generating parameters are known, each estimator can be compared with the true conditional quantiles.

## Methods

| Method | Description |
| --- | --- |
| Naive | Estimates each quantile using posterior mean parameters and the estimated student intercept. |
| Corrected | Adjusts the student intercept and residual variance using information across grades. |
| QRSubsets | Selects a predictor subset for each grade and quantile, then applies the student-level correction. |
| rqPen | Fits adaptive-LASSO quantile regression separately by grade after subtracting estimated student intercepts. |

The default design has three grades, 20 predictors and seven quantiles ranging from 0.01 to 0.99. The first six predictors affect both the mean and the residual scale.

## Requirements

Place `pm2_5.R` and `simulation_v1_f.stan` in the R working directory. The script compiles the Stan model at startup, so a working RStan C++ toolchain is required. 

```r
install.packages(c("tidyverse", "MASS", "rqPen", "rstan", "devtools"))
devtools::install_github("jfeldman396/QRSubsets")
```

## Run one replication

In RStudio, run the setup and function definitions through the end of `make_metric_boxplot()`, stopping before **Example usage**. Sourcing the entire script starts the full simulation. The following example fits the median for 300 students.

```r
one <- run_one_sim(
  N_val = 300, sigma_a_val = 10, p = 8,
  TAU = 0.50, seed = 123
)

subset(one$calibration, grade == 1 & split == "test")
subset(one$selection, grade == 1)
```

## Full study and outputs

The full study runs 200 replications per setting. It varies sample size (1,000, 2,000 or 5,000 students) and random-intercept standard deviation (5, 15 or 20) in separate experiments. Practically, one needs to manually change the value of both parameters to produce different outcomes. Based on the current build of the code, the two output files created are two `.rds` files, namely `sim_N_200_train_test.rds` and `sim_sigma_a_200_train_test.rds`.

Before running `Rscript pm2_5.R`, update the final plotting example to read the `.rds` file generated above. The current example looks for `sim_N_200_test.rds`.

Results include empirical calibration, mean quantile check loss and variable-selection rates. Calibration is the fraction of responses at or below the estimated quantile. For example, at `tau = 0.90`, the target fraction is 0.90. See plots for an example of test check loss and test calibration under different settings considered.

## Section 2: Comparison with Gupta et al.

The study compares two Bayesian methods for longitudinal quantile regression:

- **DA-QR** (decision-analytic quantile regression), the proposed method
- **Gupta et al.**, the longitudinal asymmetric Laplace (AL) quantile regression of Gupta, Mirghasemi and Rahman (2021), with a Bayesian LASSO prior added for variable selection

They are compared on **variable selection** and on **prediction of held-out scores**. Everything is in one file, [`daqr_study.R`](daqr_study.R), and runs with one command. This study uses only simulated data.

### Quick start

Install the packages. A C++ compiler is also needed (Xcode Command Line Tools on macOS, Rtools on Windows).

```r
install.packages(c("Rcpp", "RcppArmadillo", "leaps", "ggplot2", "rstan", "remotes"))
remotes::install_github("jfeldman396/QRSubsets")
```

Try a small run first (about a minute on a recent Mac):

```r
source("daqr_study.R")
res <- run_study(n_reps = 2, sample_sizes = 1000, workers = 4, out_dir = "test_results")
```

Then run the full study (about 2.5 hours with 12 workers on a 14-core Mac):

```r
res <- run_study(n_reps = 100, sample_sizes = c(1000, 2000, 5000), workers = 12)

res$selection_summary   # TPR, FNR, TNR, FPR
res$heldout_summary     # check loss and calibration
```

Progress is saved about once a minute. If a run stops, repeat the same command to resume it. Raising `n_reps` or adding sample sizes runs only what is missing.

### Simulation design

For student $i$ and grade $g = 1, 2, 3$, scores follow a longitudinal linear location-log scale (L-LLLS) model:

$$y_{ig} = \mu_{ig} + a_i + \epsilon_{ig}, \qquad a_i \sim N(0, \sigma_a^2), \qquad \epsilon_{ig} \sim N(0, \sigma_{ig}^2)$$

$$\mu_{ig} = \alpha + \gamma^g + x_i^\top \gamma, \qquad \sigma_{ig} = \sigma \exp\left\{(\xi^g + x_i^\top \xi)/2\right\}$$

- 20 independent standard normal predictors, constant across grades
- 6 relevant predictors ($\gamma_j = 2$, $\xi_j = 0.05$) and 14 irrelevant ones (both 0)
- $\alpha = 450$, $\sigma_a = 10$, $\gamma^g \in \{-2, 0, 2\}$, $\xi^g \in \{-0.05, 0, 0.05\}$, and $\gamma^\top\gamma / \sigma^2 = 0.5$
- $n = 1000$, $2000$ and $5000$ students, with 100 datasets each

### Methods

| | DA-QR | Gupta et al. |
|---|---|---|
| Model | Normal L-LLLS | Longitudinal ALD regression |
| Fits per dataset | One, for all grades and quantiles | One per quantile |
| Grade- and quantile-specific coefficients | From a decision analysis of the fitted model's quantiles | Estimated directly |
| Variable selection | Smallest acceptable subset | 95% HPD interval excludes zero |
| Computation | MCMC (Gibbs with Metropolis and slice steps) | MCMC (blocked Gibbs) |

Both methods use the scores from all grades to estimate the student effect. DA-QR does not use the check loss or an AL likelihood for fitting; the check loss is used only for evaluation.

### Evaluation

- **Variable selection:** true positive, false negative, true negative and false positive rates at $\tau$ = 0.01, 0.10, 0.25, 0.50, 0.75, 0.90 and 0.99.
- **Held-out prediction:** one random score per student is withheld, and both methods are refitted to the remaining scores. Predictions are evaluated at $\tau$ = 0.01, 0.50 and 0.99 by
  - check loss (lower is better), and
  - calibration, the proportion of withheld scores at or below the predicted quantile (should be close to $\tau$).

### Main options of `run_study()`

| Argument | Meaning |
|---|---|
| `n_reps`, `sample_sizes` | Datasets per sample size, and the sample sizes |
| `workers` | Number of parallel R processes (one core each) |
| `parts` | `"selection"`, `"heldout"` or both |
| `selection_methods` | Methods included in variable selection |
| `taus_selection`, `taus_heldout` | Quantile levels |
| `mcmc_daqr`, `mcmc_gupta` | MCMC settings |
| `plot_methods` | Methods shown in the figures; add `"Truth"` for the benchmark |
| `out_dir` | Output folder |

Seeds are fixed for each dataset and fit, so results do not depend on the number of workers. The code was run with R 4.5.3 on macOS.

### Reference

Gupta, A., Mirghasemi, S., and Rahman, M. A. (2021). Heterogeneity in food expenditure among US families: Evidence from longitudinal quantile regression. *Indian Economic Review*, 56, 25–48. https://doi.org/10.1007/s41775-020-00101-6
