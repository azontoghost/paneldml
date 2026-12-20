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
paneldml_plpiv(data, y, d, x, z, unit_id, time_id, fe = c(unit_id, time_id),
  fe_strategy = c("within", "cre", "cre_twoway", "none"),
  ml_y = "rust_lasso", ml_d = "rust_lasso", ml_z = "rust_lasso",
  resampling = c("two_way_kfold", "unit_kfold", "block_time_kfold"),
  k_unit = 5L, k_time = 5L, embargo = 0L, cluster = unit_id,
  null_theta = 0, n_reps = 1L, seed = 42L)

paneldml_irm(data, y, d, x, unit_id, time_id,
  fe_strategy = c("cre", "none"), estimand = c("ate", "att"),
  ml_g0 = "rust_gbdt", ml_g1 = "rust_gbdt", ml_m = "rust_lasso",
  resampling = c("unit_kfold", "two_way_kfold", "block_time_kfold"),
  k_unit = 5L, k_time = 5L, embargo = 0L, cluster = unit_id,
  trimming_threshold = 0.01, normalize_ipw = TRUE, n_reps = 1L, seed = 42L)

paneldml_did(data, y, d, x, unit_id, time_id, cohort_id,
  control_group = c("not_yet_treated", "never_treated"),
  min_event_time = -4L, max_event_time = 6L,
  ml_m = "rust_lasso", ml_p = "rust_lasso",
  k_unit_folds = 4L, n_boot = 1000L,
  weights = c("mammen", "rademacher"), alpha = 0.05, seed = 42L)

paneldml_abdml(data, y, d, x, unit_id, time_id, n_lags = 1L,
  include_lagged_y = FALSE, absorb_time_fe = TRUE,
  ml_y = "rust_lasso", ml_d = "rust_lasso", ml_z = "rust_lasso",
  k_unit_folds = 5L, cluster = c(unit_id, time_id),
  null_theta = 0, n_reps = 1L, seed = 42L)

paneldml_ppml(data, y, d, x, unit_id, time_id, fe = c(unit_id, time_id),
  ml_y = "rust_lasso", ml_d = "rust_lasso",
  resampling = c("unit_kfold", "two_way_kfold", "block_time_kfold"),
  k_unit = 5L, k_time = 5L, embargo = 0L,
  cluster = c(unit_id, time_id), n_reps = 1L, seed = 42L)

paneldml_ipcw(data, y, d, x, observed, unit_id, time_id,
  fe = c(unit_id, time_id),
  fe_strategy = c("cre", "within", "cre_twoway", "none"),
  ml_y = "rust_lasso", ml_d = "rust_lasso", ml_s = "rust_gbdt",
  resampling = c("unit_kfold", "two_way_kfold", "block_time_kfold"),
  k_unit = 5L, k_time = 5L, embargo = 0L, trimming_threshold = 0.05,
  cluster = c(unit_id, time_id), n_reps = 1L, seed = 42L)

conley_vce(fit, lat, lon, time_id = NULL, cutoff_km = 250)

dyadic_vce(fit, origin_id, dest_id)

policy_tree(fit, moderators, depth = 2L, unit_cost = 0, min_leaf_share = 0.1)
}
\arguments{
\item{data}{Panel data frame.}
\item{y, d, x, z, observed}{Outcome, treatment, covariate, instrument, and observation indicator column names.}
\item{unit_id, time_id, cohort_id, origin_id, dest_id}{Panel, cohort, or network ID column names.}
\item{fe, cluster}{Character vectors of fixed-effect and cluster column names.}
\item{fe_strategy, estimand, resampling, control_group}{Character configuration flags.}
\item{k_unit, k_time, k_unit_folds, embargo, n_lags, n_reps, n_boot, seed}{Integer cross-fitting, lag, bootstrap, and seed controls.}
\item{include_lagged_y, absorb_time_fe, normalize_ipw}{Logical specification toggles.}
\item{null_theta, trimming_threshold, cutoff_km, unit_cost, min_leaf_share, alpha}{Numeric tuning and hypothesis parameters.}
\item{min_event_time, max_event_time, depth}{Integer event-study bounds and policy tree depth.}
\item{ml_y, ml_d, ml_z, ml_g0, ml_g1, ml_m, ml_p, ml_s}{Pure-Rust learner identifiers or R callback functions.}
\item{weights}{Multiplier distribution (\code{"mammen"} or \code{"rademacher"}).}
\item{fit}{A fitted \code{paneldml} model object.}
\item{lat, lon}{Column names of geographic coordinates in decimal degrees.}
\item{moderators}{Character vector of moderator column names.}
}
\value{A named list containing point estimates, standard errors, scores, diagnostics, or policy rules.}
