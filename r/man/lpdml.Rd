\name{lpdml}
\alias{lpdml}
\title{Dynamic Local Projection Double Machine Learning (LPDML)}
\description{
Estimates dynamic cumulative impulse response functions across horizons
\code{h = 0..H} with automatic horizon-expanded calendar embargoes and
simultaneous wild cluster multiplier confidence bands.
}
\usage{
lpdml(
  formula,
  data,
  id = NULL,
  fe_strategy = c("cre", "within", "cre_twoway", "ife", "none"),
  max_horizon = 4L,
  outcome_spec = c("long_difference", "level"),
  auto_horizon_embargo = TRUE,
  ml_y = "rust_lasso",
  ml_d = "rust_lasso",
  resampling = c("two_way_kfold", "unit_kfold", "block_time_kfold"),
  n_folds = c(5L, 5L),
  embargo = 0L,
  vce = c("cluster", "driscoll_kraay", "newey_west"),
  cluster = NULL,
  n_reps = 1L,
  n_boot = 2000L,
  weights = c("mammen", "rademacher"),
  level = 0.95,
  seed = 42L
)
}
\arguments{
\item{formula}{Three-part formula \code{y ~ d | x1 + x2 | fe1 + fe2}.}
\item{data}{Panel data frame.}
\item{id}{Character vector giving unit and time IDs.}
\item{fe_strategy}{Fold-isolated fixed-effect handling.}
\item{max_horizon}{Maximum forecast horizon \code{H}.}
\item{outcome_spec}{Either \code{"long_difference"} or \code{"level"}.}
\item{auto_horizon_embargo}{If \code{TRUE}, widens embargo to \code{max(embargo, h + 1)}.}
\item{ml_y}{Outcome nuisance learner specification.}
\item{ml_d}{Treatment nuisance learner specification.}
\item{resampling}{Cross-fitting split strategy.}
\item{n_folds}{Integer or length-2 vector of folds.}
\item{embargo}{Minimum temporal embargo buffer.}
\item{vce}{Covariance estimator type.}
\item{cluster}{Character vector of cluster ID columns.}
\item{n_reps}{Number of repeated cross-fitting runs.}
\item{n_boot}{Number of wild cluster bootstrap draws.}
\item{weights}{Multiplier weight distribution (\code{"mammen"} or \code{"rademacher"}).}
\item{level}{Nominal confidence level for simultaneous bands.}
\item{seed}{Integer PRNG seed.}
}
\value{An object of class \code{"paneldml_lpdml"}.}
