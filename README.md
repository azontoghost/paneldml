# paneldml

[![CI & Equivalence](https://github.com/azontoghost/paneldml/actions/workflows/ci-release.yml/badge.svg)](https://github.com/azontoghost/paneldml/actions/workflows/ci-release.yml)
[![PyPI version](https://img.shields.io/pypi/v/paneldml.svg)](https://pypi.org/project/paneldml/)
[![CRAN status](https://www.r-pkg.org/badges/version/paneldml)](https://CRAN.R-project.org/package=paneldml)
[![Stata](https://img.shields.io/badge/Stata-17%2B%20SPI%20Plugin-1a5276.svg)](#stata)
[![Rust MSRV](https://img.shields.io/badge/Rust-1.78%2B-dea584.svg)](https://www.rust-lang.org/)
[![License](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](#license)

**Panel-Native Double/Debiased Machine Learning with High-Dimensional Fixed Effects, Interactive Factors, and Multi-Way Inference in Python, R, and Stata.**

`paneldml` is a unified causal econometrics suite powered by a single pure-Rust core (`paneldml-core`). Rather than bolting panel data onto cross-sectional DML pipelines, `paneldml` embeds panel structure directly into every stage of estimation—eliminating cross-fold fixed-effect leakage, nonlinear demeaning distortion, and serial or cross-sectional under-coverage while delivering bit-identical results across Python, R, and Stata (within $10^{-10}$) for any shared integer seed.

---

## Key Capabilities

* **Five Core Panel-Native Estimators & Extensions:** Partially Linear Panel Regression (`PLPR`), Panel Instrumental Variables (`PLPIV`), Binary-Treatment Interactive Panel Models (`IRM_Panel` ATE/ATT with Hájek weights), Dynamic Local Projection DML (`LPDML`), Dynamic Panel Forward Orthogonal Deviations (`ABDML` via Arellano–Bover Helmert transforms), Staggered DiD & Event-Study DML (`StaggeredDiD`), and Conditional Average Treatment Effect projections (`CATE_Panel`: Moderator BLP, BLP Calibration, GATES, and CLAN).
* **Eight Frontier Panel Research Extensions:** Staggered DiD & Event-Study DML (`StaggeredDiD` / `CSDML`), Zero-Preserving Poisson/Gravity DML (`PPML_DML`), Attrition-Robust Inverse Probability of Censoring Weighting (`IPCW_Panel`), Counterfactual Policy Welfare (`PolicyValue`), Auditable Depth-2 Policy Trees (`PolicyTree`), Discounted Multi-Horizon Policy Optimization (`DynamicPolicy`), Continuous-Treatment Dose-Response (`GPS_DML`), and Two-Way Clustered Panel Power & MDE (`PanelPower`).
* **Fold-Isolated Fixed Effects & Factor Absorption:** Conjugate-Gradient-accelerated multi-way HDFE (`within`) with cascading singleton pruning, Mundlak–Chamberlain Correlated Random Effects (`cre`, `cre_twoway`), first differences (`fd`), Arellano–Bover Helmert FOD (`ABDML`), and Bai (2009) Interactive Fixed Effects (`ife`) via dual-aspect Gram SVD, EM-SVD unbalanced matrix completion, automatic Bai–Ng ($IC_{p1}$, $IC_{p2}$) or Ahn–Horenstein rank selection, and Dhaene–Jochmans split-panel jackknife debiasing.
* **Leakage-Free Panel Cross-Fitting & Pure-Rust ML:** Deterministic `unit_kfold`, embargoed `block_time_kfold`, and checkerboard `two_way_kfold` splits, with automatic horizon-safe embargo widening ($e_h \ge h + 1$) in `LPDML`, paired with pure-Rust `ElasticNetLearner`, Histogram GBDT (`GbdtLearner`), and NNLS `SuperLearner` stacking alongside host Python/R learners.
* **Panel-Valid Inference & Post-Estimation Audits:** Multi-way Cameron–Gelbach–Miller clustering with spectral PSD clamping, calendar-aware Driscoll–Kraay (`scc`) and Panel Newey–West (`hac`) estimators with Bartlett/Parzen kernels and automatic Andrews (1991) / Newey–West (1994) bandwidths, spatial Haversine Conley (`conley_vce`) and Cameron–Miller dyadic network (`dyadic_vce`) covariance estimators, additive multi-way wild cluster multiplier bootstraps (Mammen/Rademacher) for simultaneous sup-$t$ bands, Chernozhukov et al. (2022) OVB sensitivity bounds ($RV$, $RV_\alpha$, covariate benchmarking, 2D contours), and automated AR(1) / parallel Pesaran CD diagnostics.
* **Pure-Rust Speed & Zero External BLAS Fragility:** Built on `faer` (SIMD linear algebra), `rayon` (work-stealing multithreading), and `ChaCha8Rng` (stream-deterministic PRNG) with zero-copy bindings for NumPy/Polars/Pandas (`PyO3`) and R `SEXP` matrices (`extendr`), plus precompiled native `.plugin` binaries for Stata across Windows, macOS (Apple Silicon & Intel), and Linux.

---

## Complete 13-Model Suite Overview

| Tier | Model | Target Estimand / Identification | Python / R / Stata Entry Points |
|---|---|---|---|
| **Core** | **`PLPR`** | Partially linear panel causal effect $\theta_0$ (HDFE / CRE / FD / IFE) | `pdml.PLPR` · `plpr()` · `paneldml plpr` |
| **Core** | **`PLPIV`** | Endogenous treatment with multi-IV $Z_{it}$, Wald $F$ & Anderson–Rubin $\chi^2$ | `pdml.PLPIV` · `plpiv()` · `paneldml plpiv` |
| **Core** | **`IRM_Panel`** | Binary treatment ATE / ATT with Hájek-normalized AIPW & CRE | `pdml.IRM_Panel` · `irm_panel()` · `paneldml irm` |
| **Core** | **`LPDML`** | Dynamic impulse response $\theta_h$ ($h=0\dots H$) with auto-embargo $e_h \ge h+1$ | `pdml.LPDML` · `lpdml()` · `paneldml lpdml` |
| **Core** | **`CATE_Panel`** | Heterogeneous effects: Moderator BLP, BLP calibration, GATES & CLAN | `CATEPanel` · `cate_blp()`/`cate_gates()` · `paneldml_cate` |
| **Frontier** | **`CSDML`** | Staggered adoption cohort-time $\text{ATT}(g,t)$ & event-study $\theta(e)$ | `pdml.CSDML` · `cs_dml()` · `paneldml csdml` |
| **Frontier** | **`PPML_DML`** | Zero-preserving multiplicative Poisson / gravity HDFE exponential score | `pdml.PPML_DML` · `ppml_dml()` · `paneldml ppml` |
| **Frontier** | **`IPCW_Panel`** | Hájek-stabilized cross-fitted survival weighting for non-random attrition | `pdml.IPCW_Panel` · `ipcw_panel()` · `paneldml ipcw` |
| **Frontier** | **`PolicyValue`** | Counterfactual policy value $V(\pi) = \frac{1}{n}\sum \pi(X_{it})(\Gamma_{it}-c)$ & Qini | `cate.policy_value()` · `policy_value()` · `paneldml_policy` |
| **Frontier** | **`PolicyTree`** | Shallow depth-2 auditable policy tree search over moderators $\mathcal{T}_2$ | `cate.fit_policy_tree()` · `policy_tree()` · `paneldml_policy` |
| **Frontier** | **`DynamicPolicy`** | Discounted multi-horizon LPDML policy optimization $\sum_h \beta^h V_h(\pi)$ | `pdml.DynamicPolicy` · `dynamic_policy()` · `paneldml_policy` |
| **Frontier** | **`GPS_DML`** | Continuous-treatment Generalized Propensity Score dose-response $\mu(d), \theta(d)$ | `pdml.GPS_DML` · `gps_dml()` · `paneldml gps` |
| **Frontier** | **`PanelPower`** | Analytical two-way clustered design effect $\text{DEFF}_{\text{2way}}$ & $\text{MDE}_{\text{CGM}}$ | `pdml.PanelPower` · `panel_power()` · `paneldml_power` |

---

## Feature Comparison

| Capability | **`paneldml`** (Py / R / Stata) | `DoubleML` (Py / R) | `ddml` (Stata) | `fixest` / `reghdfe` | `xtdml` (R) | `lpirf` (R / Stata) |
|---|---|---|---|---|---|---|
| **Multi-way HDFE (fold-isolated)** | Yes (CG-accelerated) | No | Manual | Full-sample linear | 1-way / 2-way | Linear only |
| **CRE (Mundlak) & First-Diff DML** | Built-in | Manual | Manual | No | CRE / WG | No |
| **Interactive Fixed Effects (Bai)** | EM-SVD + $IC_{p2}$ / ER | No | No | No | No | No |
| **Panel Cross-Fitting** | Unit, Block+Embargo, 2-Way | Clustered only | 1-way cluster | N/A | Unit only | N/A |
| **Core & Frontier Suite** | 5 Core + 8 Frontier | PLR, PLIV, IRM | PLR, PLIV, IRM | Linear / GLM | PLPR only | Linear LP |
| **Panel Covariance (VCE)** | CGM Multi-Way, DK, NW + PSD | HC / 1-way | 1-way / 2-way | CGM, DK, NW | 1-way | NW / DK |
| **Simultaneous Wild Bootstrap** | Multi-way (Mammen / Rad.) | IID multiplier | No | No | No | Pointwise only |
| **OVB Sensitivity & CD Audit** | Clustered CIs + Pesaran CD | IID OVB | No | No | No | No |
| **Compiled Core & Equivalence** | Shared Rust (`faer`) | Separate Py / R | Mata / Py | C++ / Mata | Pure R | C++ / Mata |

---

## Installation

### Python

Prebuilt `abi3` binary wheels (Python 3.9+, Linux `manylinux`, macOS `arm64`/`x86_64`, Windows `x64`) require no Rust toolchain:

```bash
pip install paneldml

# Optional extras for Polars/Pandas, scikit-learn/LightGBM, and Matplotlib plotting
pip install "paneldml[data,ml,plot]"
```

### R

Install the offline-vendored CRAN source release (requires `rustc >= 1.78` and `cargo`):

```r
# From CRAN (once published)
install.packages("paneldml")

# Or from a GitHub Release offline CRAN tarball
install.packages(
  "https://github.com/azontoghost/paneldml/releases/latest/download/paneldml_0.1.0.tar.gz",
  repos = NULL,
  type = "source"
)
```

### Stata

Requires Stata 17+. `net install` automatically downloads the precompiled `.plugin` binary matching your OS and CPU architecture (`win64`, `mac_arm64`, `mac_x86_64`, or `linux64`):

```stata
net install paneldml, from("https://raw.githubusercontent.com/azontoghost/paneldml/main/stata") replace
help paneldml
```

### Building from Source (All Targets)

```bash
git clone https://github.com/azontoghost/paneldml.git
cd paneldml

# 1. Pure-Rust core test suite (no Python/R/Stata required)
cargo test --release

# 2. Local Python editable wheel
(cd python && maturin develop --release)

# 3. Local Stata SPI plugin (requires StataCorp stplugin.h/.c in crates/paneldml-stata/vendor/spi/)
cargo build -p paneldml-stata --release

# 4. Offline-vendored R source tarball
bash scripts/vendor_r_cran.sh && R CMD build --no-manual r
```

---

## Side-by-Side Quickstart: `PLPR` + `CATE_Panel` (Identical Across Languages)

All three snippets estimate the exact same Partially Linear Panel Regression (`PLPR`) with multi-way HDFE (`firm_id` and `industry#year`), checkerboard `two_way_kfold` cross-fitting, native Rust coordinate-descent Lasso, two-way CGM clustered SEs, and Mammen wild cluster bootstrap (`seed = 42`), followed by dependence diagnostics, OVB sensitivity bounds, and CATE heterogeneity (Moderator BLP, GATES, and CLAN).

### Python

```python
import paneldml as pdml
from paneldml.cate import CATEPanel

# 1. PLPR with multi-way HDFE, checkerboard cross-fitting, two-way clustering & wild bootstrap
fit = pdml.PLPR(
    data=df, y="log_output", d="shock", x=["k", "l", "rd"],
    fe=["firm_id", "industry#year"], unit_id="firm_id", time_id="year",
    fe_strategy="within", ml_y="rust_lasso", ml_d="rust_lasso",
    resampling="two_way_kfold", n_folds=(5, 5),
    vce="cluster", cluster=["firm_id", "year"], n_reps=3, seed=42,
).fit().bootstrap(n_boot=2000, weights="mammen")

print(fit.summary())

# 2. Orthogonalization, AR(1) & Pesaran CD diagnostics + OVB sensitivity bounds
diag = fit.diagnostics()
sens = fit.sensitivity(r2_y=0.05, r2_d=0.05, theta_null=0.0)

# 3. CATE Heterogeneity: Moderator BLP, Sorted GATES, CLAN & simultaneous plots
cate = CATEPanel(fit)
blp = cate.blp(moderators=["firm_size", "export_share"], n_boot=2000, weights="mammen", seed=42)
gates = cate.gates(n_groups=5, ml_cate="rust_lasso", n_boot=2000, weights="mammen", seed=42)

print(gates)
print(gates.clan(["firm_size", "export_share", "k"]))
fig, ax = gates.plot()
```

### R

```r
library(paneldml)
library(patchwork)

# 1. PLPR with 3-part formula, two-way clustering & wild bootstrap
fit <- plpr(
  log_output ~ shock | k + l + rd | firm_id + industry^year,
  data = df, id = c("firm_id", "year"), fe_strategy = "within",
  ml_y = "rust_lasso", ml_d = "rust_lasso",
  resampling = "two_way_kfold", n_folds = c(5L, 5L),
  vce = "cluster", cluster = c("firm_id", "year"), n_reps = 3L, seed = 42L
)
boot <- wild_bootstrap(fit, n_boot = 2000L, weights = "mammen", seed = 143L)
summary(fit)

# 2. Diagnostics & OVB sensitivity (with 2D contour plot)
diag <- panel_diagnostics(fit)
sens <- ovb_sensitivity(fit, r2_y = 0.05, r2_d = 0.05, theta_null = 0.0)
summary(diag)
summary(sens)

# 3. CATE Heterogeneity: Moderator BLP, Sorted GATES, CLAN & patchwork figure
blp   <- cate_blp(fit, moderators = ~ firm_size + export_share, n_boot = 2000L, seed = 42L)
gates <- cate_gates(fit, n_groups = 5L, ml_cate = "rust_lasso", n_boot = 2000L, seed = 42L)
clan(gates, variables = c("firm_size", "export_share", "k"))

plot(blp) + plot(gates) + plot_layout(widths = c(1, 1.3))
```

### Stata

```stata
* 1. PLPR with multi-way HDFE, checkerboard cross-fitting, two-way clustering & wild bootstrap
paneldml plpr log_output shock (k l rd), absorb(firm_id industry#year) ///
    id(firm_id year) festrategy(within) mly(rust_lasso) mld(rust_lasso) ///
    resampling(two_way_kfold) kfolds(5 5) reps(3) ///
    vce(cluster firm_id year) boot(2000) weights(mammen) seed(42)

* Standard ereturn post-estimation works natively
margins, dydx(shock)

* 2. Diagnostics & OVB sensitivity (reads in-memory Rust LAST_FIT cache directly)
paneldml_diag
paneldml_sens, r2y(0.05) r2d(0.05) null(0) contour

* 3. CATE Heterogeneity: Moderator BLP, Sorted GATES, simultaneous plot & CLAN export
paneldml_cate blp firm_size export_share, boot(2000) weights(mammen) seed(42)
paneldml_cate gates, ngroups(5) boot(2000) plot genproxy(cate_hat) gengroup(cate_q5) seed(42)
tabstat firm_size export_share k if inlist(cate_q5, 1, 5), by(cate_q5) stat(mean sd n)
```

---

## Remaining Core Panel Estimators

### 1. Panel Instrumental Variables (`PLPIV`) with Weak-IV Wald $F$ & Anderson–Rubin $\chi^2$

Estimates endogenous treatment effects using one or more instruments $Z_{it}$ (e.g., Bartik shift-share shocks), residualizing $Y$, $D$, and every instrument column strictly inside each fold and reporting multi-way clustered first-stage Wald $F$ and weak-IV-robust Anderson–Rubin $\chi^2$ statistics.

```python
# Python
iv_fit = pdml.PLPIV(
    data=cz_df, y="emp_growth", d="robot_exposure",
    x=["manuf_share", "college_share", "routine_idx"],
    z=["bartik_eu_robots", "bartik_lagged_mix"],
    fe=["cz_id", "division#decade"], unit_id="cz_id", time_id="decade",
    fe_strategy="within", ml_y="rust_lasso", ml_d="rust_lasso",
    resampling="two_way_kfold", n_folds=(5, 3),
    vce="cluster", cluster=["cz_id", "decade"], seed=42,
).fit()
print(iv_fit.summary())        # Includes First-Stage Wald F & Anderson-Rubin chi2
```

```r
# R (4-part formula: y ~ d | controls | fixed_effects | instruments)
iv_fit <- plpiv(
  emp_growth ~ robot_exposure | manuf_share + college_share + routine_idx |
    cz_id + division^decade | bartik_eu_robots + bartik_lagged_mix,
  data = cz_df, id = c("cz_id", "decade"), fe_strategy = "within",
  ml_y = "rust_lasso", ml_d = "rust_lasso",
  resampling = "two_way_kfold", n_folds = c(5L, 3L),
  vce = "cluster", cluster = c("cz_id", "decade"), seed = 42L
)
summary(iv_fit)
```

```stata
* Stata (second parenthesized block supplies instrument list Z)
paneldml plpiv emp_growth robot_exposure ///
    (manuf_share college_share routine_idx) (bartik_eu_robots bartik_lagged_mix), ///
    absorb(cz_id division#decade) id(cz_id decade) festrategy(within) ///
    resampling(two_way_kfold) kfolds(5 3) vce(cluster cz_id decade) seed(42)
```

### 2. Binary-Treatment Interactive Panel Model (`IRM_Panel` — ATE & ATT)

Avoids nonlinear demeaning distortion on binary treatments $D_{it} \in \{0, 1\}$ by pairing Mundlak–Chamberlain Correlated Random Effects (`cre` or `cre_twoway`) with Hájek-normalized AIPW doubly robust scores ($\Gamma_{it}$), propensity overlap trimming, and direct handoff to `CATEPanel`.

```python
# Python
irm_fit = pdml.IRM_Panel(
    data=df, y="log_output", d="adopted_ai", x=["k", "l", "rd", "export_share"],
    fe=["firm_id", "year"], unit_id="firm_id", time_id="year",
    fe_strategy="cre", target="ATE", trimming=0.02,
    ml_y="rust_lasso", ml_d="rust_lasso",
    resampling="two_way_kfold", n_folds=(5, 4),
    vce="cluster", cluster=["firm_id", "year"], seed=42,
).fit()
print(irm_fit.summary())
gates = CATEPanel(irm_fit).gates(n_groups=5, n_boot=2000, weights="mammen", seed=42)
```

```r
# R
irm_fit <- irm_panel(
  log_output ~ adopted_ai | k + l + rd + export_share | firm_id + year,
  data = df, id = c("firm_id", "year"), fe_strategy = "cre",
  target = "ATE", trimming = 0.02,
  resampling = "two_way_kfold", n_folds = c(5L, 4L),
  vce = "cluster", cluster = c("firm_id", "year"), seed = 42L
)
summary(irm_fit)
```

```stata
* Stata
paneldml irm log_output adopted_ai (k l rd export_share), ///
    absorb(firm_id year) id(firm_id year) festrategy(cre) ///
    resampling(two_way_kfold) kfolds(5 4) vce(cluster firm_id year) seed(42)
paneldml_cate gates, ngroups(5) boot(2000) plot genproxy(cate_hat) gengroup(cate_q5)
```

### 3. Dynamic Local Projections (`LPDML`), External SuperLearner Stacking & Bai (2009) `IFE`

Estimates horizon-specific impulse responses $\theta_h$ ($h = 0, \dots, H$) with automatic calendar-time embargo widening ($e_h = \max(e, h + 1)$) so future leads $Y_{i,t+h}$ never leak into training folds, and constructs simultaneous sup-$t$ confidence bands across all horizons in a single multi-way wild cluster bootstrap.

```python
# Python: Dynamic LPDML + LightGBM / Lasso SuperLearner stacking
from lightgbm import LGBMRegressor
from sklearn.linear_model import LassoCV

stack = [LGBMRegressor(n_estimators=150, num_leaves=31, random_state=42, verbose=-1), LassoCV(cv=5)]
lp = pdml.LPDML(
    data=macro_df, y="gdp_growth", d="policy_shock", x=controls,
    fe=["country_id", "year"], unit_id="country_id", time_id="year",
    fe_strategy="cre", ml_y=stack, ml_d=stack,
    max_horizon=6, outcome_spec="long_difference",
    resampling="two_way_kfold", n_folds=(5, 4),
    vce="cluster", cluster=["country_id", "year"], seed=42,
).fit().bootstrap(n_boot=2000, weights="mammen")
fig, ax = lp.plot()
```

```r
# R: Dynamic LPDML with simultaneous IRF plot + Bai (2009) Interactive Fixed Effects (IFE)
lp <- lpdml(
  gdp_growth ~ policy_shock | infl + trade + inv | country_id + year,
  data = macro_df, id = c("country_id", "year"), fe_strategy = "cre",
  max_horizon = 6L, outcome_spec = "long_difference", auto_horizon_embargo = TRUE,
  resampling = "two_way_kfold", n_folds = c(5L, 4L),
  vce = "cluster", cluster = c("country_id", "year"), n_boot = 2000L, seed = 42L
)
plot(lp)

# Bai (2009) IFE with automatic IC_p2 / ER factor rank selection + Driscoll-Kraay SEs
fit_ife <- plpr(
  gdp_growth ~ policy_shock | infl + trade + inv | country_id + year,
  data = macro_df, id = c("country_id", "year"), fe_strategy = "ife",
  vce = "driscoll_kraay", seed = 42L
)
```

```stata
* Stata: Dynamic LPDML (auto-embargo e_h >= h+1) & Interactive Fixed Effects (IFE)
paneldml lpdml gdp_growth policy_shock (infl trade inv), ///
    absorb(country_id year) id(country_id year) festrategy(cre) ///
    horizon(6) resampling(two_way_kfold) kfolds(5 4) ///
    vce(cluster country_id year) boot(2000) weights(mammen) seed(42)

paneldml plpr gdp_growth policy_shock (infl trade inv), ///
    absorb(country_id year) id(country_id year) festrategy(ife) ///
    vce(driscoll_kraay) seed(42)
```

---

## Frontier Panel Research Extensions (8 Models)

Beyond the five core estimators, `paneldml` integrates eight specialized panel DML modules built on the same pure-Rust `HdfeSolver`, multi-way CGM/HAC VCE, and simultaneous wild cluster bootstrap engines:

```python
import paneldml as pdml
from paneldml.cate import CATEPanel

# 1. Staggered DiD & Event-Study DML (CSDML): cohort-time ATT(g, t) + uniform event-study bands
cs = pdml.CSDML(
    data=panel_df, y="log_wage", cohort="first_treat_year", x=controls,
    unit_id="worker_id", time_id="year", control_group="never_treated",
    resampling="unit_kfold", n_folds=5, vce="cluster", cluster=["worker_id", "year"], seed=42,
).fit().bootstrap(n_boot=2000, weights="mammen")

# 2. High-Dimensional FE Poisson / Gravity DML (PPML_DML): zero-preserving multiplicative scores
ppml = pdml.PPML_DML(
    data=trade_df, y="bilateral_exports", d="rta_indicator", x=gravity_controls,
    fe=["exporter#year", "importer#year", "pair_id"], unit_id="pair_id", time_id="year",
    resampling="unit_kfold", n_folds=5, vce="cluster", cluster=["pair_id", "year"], seed=42,
).fit()

# 3. Attrition-Robust Panel DML (IPCW_Panel): Hajek-stabilized survival weights for non-random exit
ipcw = pdml.IPCW_Panel(
    data=firm_df, y="log_tfp", d="grant", observed="in_sample", x=controls,
    fe=["firm_id", "year"], unit_id="firm_id", time_id="year",
    fe_strategy="within", resampling="two_way_kfold", n_folds=(5, 4), seed=42,
).fit()

# 4 & 5. Counterfactual Policy Value V(pi) & Shallow Depth-2 Auditable Policy Tree (T_2)
cate = CATEPanel(irm_fit, moderators=["firm_size", "export_share", "rd_intensity"])
pv   = cate.policy_value(unit_cost=0.85, budget_share=0.30, n_boot=2000, seed=42)
tree = cate.fit_policy_tree(depth=2, unit_cost=0.85, min_leaf_share=0.10)
print(tree.rules())

# 6. Dynamic Multi-Horizon Discounted Policy Optimization (DynamicPolicy)
dyn_pol = pdml.DynamicPolicy(
    lpdml_fit=lp, moderators=["debt_to_gdp", "openness"],
    discount_beta=0.95, unit_cost=0.50, depth=2,
).fit()

# 7. Continuous-Treatment Dose-Response Curve (GPS_DML): mu(d) & marginal theta(d)
gps = pdml.GPS_DML(
    data=df, y="log_output", d="subsidy_rate", x=controls,
    fe=["firm_id", "year"], unit_id="firm_id", time_id="year",
    dose_grid=25, kernel="epanechnikov", vce="cluster", cluster=["firm_id", "year"], seed=42,
).fit()

# 8. Analytical Two-Way Clustered Panel Power & MDE Calculator (PanelPower)
pwr = pdml.PanelPower(
    n_units=500, n_periods=12, rho_unit=0.35, rho_time=0.12,
    r2_nuisance_y=0.55, r2_nuisance_d=0.30, alpha=0.05, power=0.80,
).compute()
print(pwr.summary())           # Reports DEFF_2way and Minimum Detectable Effect (MDE_CGM)
```

---

## Architecture & Repository Layout

`paneldml` isolates all econometrics inside `paneldml-core` (covering `PLPR`, `PLPIV`, `IRM`, `LPDML`, `StaggeredDiD`, `ABDML`, `PPML_DML`, `IPCW_Panel`, `CATEPanel`, `PolicyTree`, Bai IFE, Conley/dyadic VCE, and HAC/CGM inference), exposing full parity across zero-copy strided `PanelView<'a>` ingestion for Python (`PyO3`) and R (`extendr`, 19 entry points), single-pass `ColumnArena` ingestion with process-wide `LAST_FIT` post-estimation caching for Stata (16 SPI commands), and 13 JSON endpoints via `paneldml-wasm`. Tier 1 pure-Rust learners (`ElasticNetLearner`, `GbdtLearner`, `RidgeLearner`, `SuperLearner`) execute in parallel via Rayon work-stealing queues; Tier 2 host callbacks (`scikit-learn`, `LightGBM`, `mlr3`) run on the host thread while keeping HDFE, IFE, VCE, and wild bootstraps multi-threaded in Rust.

```text
paneldml/
├── Cargo.toml                      # Workspace manifest (MSRV 1.78, faer, rayon, rand_chacha)
├── crates/
│   ├── paneldml-core/              # Pure-Rust econometric core (FE, IFE, ABDML, learners, VCE)
│   ├── paneldml-py/                # PyO3 + rust-numpy abi3 extension (_paneldml_rs)
│   ├── paneldml-r/                 # extendr staticlib bindings for R
│   ├── paneldml-stata/             # Stata Plugin Interface (SPI) cdylib + spi_shim.c
│   └── paneldml-wasm/              # wasm-bindgen WebAssembly JSON bridge for web workbench
├── python/                         # Python package (pyproject.toml, paneldml/, tests/)
├── r/                              # CRAN R package (DESCRIPTION, Makevars, R/, tests/)
├── stata/                          # Stata commands (.ado), SMCL help (.sthlp), stata.toc, paneldml.pkg
├── web/                            # Interactive React/TypeScript/Vitest econometrics workbench
├── benchmarks/                     # Reproducible Monte Carlo, empirical, and scaling scripts
├── scripts/                        # CRAN offline vendoring, WASM build, & benchmark sync scripts
└── .github/workflows/              # CI/CD matrix: PyPI wheels, CRAN checks, 4 Stata .plugin binaries
```

---

## Testing & Monte Carlo Benchmarks

```bash
# Rust core unit and integration tests
cargo test -p paneldml-core --release

# Python pytest suite
(cd python && pytest -v)

# R CRAN compliance check (offline vendored tarball)
bash scripts/vendor_r_cran.sh && R CMD build --no-manual r && R CMD check --as-cran --no-manual paneldml_*.tar.gz

# Generate Monte Carlo & empirical results, public Grunfeld replication, and figures
PYTHONPATH=python python benchmarks/run_paper_artifacts.py
PYTHONPATH=python python benchmarks/replication_public_datasets.py
python benchmarks/generate_paper_figures.py

# Reproducible Monte Carlo suite (DGPs 1-5 + scaling track)
cd benchmarks
make quick        # Fast CI smoke benchmark (R = 50, Python + R)
make opensource   # Full open-source paper benchmark (R = 500, Python + R)
make all          # Full tri-language replication including Stata ddml & reghdfe
```

---

## Citation

If you use `paneldml` in academic research, please cite the software and companion paper:

```bibtex
@article{Sarkodie2026paneldml,
  author  = {Sarkodie, Samuel Asumadu},
  title   = {\pkg{paneldml}: Panel-Native Double/Debiased Machine Learning with High-Dimensional Fixed Effects and Multi-Way Inference in \proglang{Python}, \proglang{R}, and \proglang{Stata}},
  journal = {Journal of Statistical Software},
  year    = {2026},
  note    = {Software version 0.1.0, \url{https://github.com/azontoghost/paneldml}}
}
```

---

## License & Contact

Dual-licensed under **MIT** or **Apache-2.0** (see `LICENSE-MIT` and `LICENSE-APACHE`; CRAN R distribution uses `MIT + file LICENSE`).

* **Author:** Samuel Asumadu Sarkodie (Independent Researcher)
* **ORCID:** [https://orcid.org/0000-0001-5035-5983](https://orcid.org/0000-0001-5035-5983)
* **Support & Issues:** [github.com/azontoghost/paneldml/issues](https://github.com/azontoghost/paneldml/issues)
* **Email:** asumadusarkodiesamuel@yahoo.com
