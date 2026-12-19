\name{estimators_extended}
\alias{estimators_extended}
\alias{paneldml_plpiv}
\alias{paneldml_irm}
\alias{paneldml_did}
\alias{paneldml_abdml}
\alias{paneldml_ppml}
\alias{paneldml_ipcw}
\alias{conley_vce}
\alias{dyadic_vce}
\alias{policy_tree}
\title{Extended Panel DML Estimators, Spatial VCE, and Policy Trees}
\description{
Provides direct R interfaces to Panel Instrumental Variables, binary
Interactive Regression, Staggered Event-Study DiD, Arellano-Bover Helmert
Forward Orthogonal Deviations, zero-preserving Poisson Pseudo-ML DML,
attrition-robust IPCW DML, spatial Haversine Conley and dyadic network
covariance estimators, and shallow auditable policy trees.
}
\usage{
paneldml_plpiv(y, d, x, z, unit_id, time_id, fe_list = list(unit_id, time_id),
  cluster_list = list(unit_id, time_id), fe_strategy = "within",
  resampling = "unit_kfold", k_unit = 5L, k_time = 4L, embargo = 0L,
  n_reps = 1L, null_theta = 0.0, learner_y = "rust_lasso",
  learner_d = "rust_lasso", learner_z = "rust_lasso", seed = 42L)

paneldml_irm(y, d, x, unit_id, time_id, cluster_list = list(unit_id),
  fe_strategy = "cre", estimand = "ate", resampling = "unit_kfold",
  k_unit = 5L, k_time = 4L, embargo = 0L, trimming = 0.01,
  normalize_ipw = TRUE, n_reps = 1L, learner_g0 = "rust_gbdt",
  learner_g1 = "rust_gbdt", learner_m = "rust_lasso", seed = 42L)

paneldml_did(y, d, x, unit_id, time_id, cohort_id,
  control_group = "not_yet_treated", min_event_time = -4L,
  max_event_time = 6L, k_unit_folds = 5L, n_boot = 500L, seed = 42L)

paneldml_abdml(y, d, x, unit_id, time_id, cluster_list = list(unit_id, time_id),
  n_lags = 2L, include_lagged_y = TRUE, absorb_time_fe = TRUE,
  k_unit_folds = 5L, n_reps = 1L, null_theta = 0.0,
  learner_y = "rust_lasso", learner_d = "rust_lasso",
  learner_z = "rust_lasso", seed = 42L)

paneldml_ppml(y, d, x, unit_id, time_id, fe_list = list(unit_id, time_id),
  cluster_list = list(unit_id, time_id), resampling = "unit_kfold",
  k_unit = 5L, k_time = 4L, embargo = 0L, n_reps = 1L,
  learner_y = "rust_lasso", learner_d = "rust_lasso", seed = 42L)

paneldml_ipcw(y, d, x, observed, unit_id, time_id,
  fe_list = list(unit_id, time_id), cluster_list = list(unit_id, time_id),
  fe_strategy = "cre", resampling = "unit_kfold", k_unit = 5L, k_time = 4L,
  embargo = 0L, trimming = 0.05, n_reps = 1L, learner_y = "rust_lasso",
  learner_d = "rust_lasso", learner_s = "rust_gbdt", seed = 42L)

conley_vce(scores, jacobian, lat, lon, time_id = NULL, cutoff_km = 250.0)

dyadic_vce(scores, jacobian, origin_id, dest_id)

policy_tree(gamma, moderators, moderator_names = colnames(moderators),
  cluster_list = list(seq_along(gamma) - 1L), depth = 2L,
  unit_cost = 0.0, min_leaf_share = 0.10)
}
\arguments{
\item{y, d, x, z, observed}{Numeric vectors/matrices of outcome, treatment, covariates, instruments, and observation indicator.}
\item{unit_id, time_id, cohort_id, origin_id, dest_id}{0-based integer panel/cohort/network IDs.}
\item{fe_list, cluster_list}{Lists of 0-based integer fixed-effect and cluster vectors.}
\item{fe_strategy, estimand, resampling, control_group}{Character configuration flags.}
\item{k_unit, k_time, k_unit_folds, embargo, n_lags, n_reps, n_boot, seed}{Integer cross-fitting, lag, bootstrap, and seed controls.}
\item{include_lagged_y, absorb_time_fe, normalize_ipw}{Logical specification toggles.}
\item{null_theta, trimming, cutoff_km, unit_cost, min_leaf_share}{Numeric tuning and hypothesis parameters.}
\item{min_event_time, max_event_time, depth}{Integer event-study bounds and policy tree depth.}
\item{learner_y, learner_d, learner_z, learner_g0, learner_g1, learner_m, learner_s}{Pure-Rust learner identifiers or \pkg{mlr3} callbacks.}
\item{scores, jacobian, lat, lon}{Orthogonal score vector, scalar Jacobian, and geographic coordinates in decimal degrees.}
\item{gamma, moderators, moderator_names}{Pseudo-outcome vector, moderator matrix, and feature labels.}
}
\value{A named list containing point estimates, standard errors, scores, diagnostics, or policy rules.}
