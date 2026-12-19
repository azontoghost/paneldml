\name{plpr}
\alias{plpr}
\title{Partially Linear Panel Regression (PLPR) via Panel-Native DML}
\description{
Fits a Partially Linear Panel Regression model with fold-isolated additive
HDFE, Correlated Random Effects, First Differences, or Bai (2009) Interactive
Fixed Effects and panel-valid cross-fitting.
}
\usage{
plpr(
  formula,
  data,
  id = NULL,
  fe_strategy = c("cre", "within", "cre_twoway", "ife", "none"),
  ml_y = "rust_lasso",
  ml_d = "rust_lasso",
  resampling = c("two_way_kfold", "unit_kfold", "block_time_kfold"),
  n_folds = c(5L, 5L),
  embargo = 0L,
  vce = c("cluster", "driscoll_kraay", "newey_west"),
  cluster = NULL,
  n_reps = 1L,
  seed = 42L
)
}
\arguments{
\item{formula}{Three-part formula \code{y ~ d | x1 + x2 | fe1 + fe2^fe3}.}
\item{data}{A data frame or compatible longitudinal panel object.}
\item{id}{Character vector of length 2 giving unit and time column names.}
\item{fe_strategy}{Fixed-effect absorption strategy inside each fold.}
\item{ml_y}{Outcome nuisance learner (\code{"rust_lasso"}, \code{"rust_gbdt"}, or \pkg{mlr3} learner).}
\item{ml_d}{Treatment nuisance learner (\code{"rust_lasso"}, \code{"rust_gbdt"}, or \pkg{mlr3} learner).}
\item{resampling}{Panel cross-fitting strategy.}
\item{n_folds}{Integer or length-2 integer vector of unit/time folds.}
\item{embargo}{Temporal embargo gap for block-time or two-way splits.}
\item{vce}{Covariance estimator (\code{"cluster"}, \code{"driscoll_kraay"}, or \code{"newey_west"}).}
\item{cluster}{Optional character vector of clustering columns.}
\item{n_reps}{Number of cross-fitting repetitions aggregated by median.}
\item{seed}{Integer seed for deterministic \code{ChaCha8Rng} streams.}
}
\value{An object of class \code{"paneldml_plpr"}.}
