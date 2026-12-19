\name{cate}
\alias{cate}
\alias{cate_blp}
\alias{cate_gates}
\alias{clan}
\title{Heterogeneous Treatment Effects: BLP, GATES, and CLAN}
\description{
Estimates moderator Best Linear Predictor (BLP), Sorted Group Average
Treatment Effects (GATES) with simultaneous uniform confidence bands, and
Classification Analysis (CLAN) across top and bottom groups.
}
\usage{
cate_blp(fit, moderators, center = TRUE, n_boot = 2000L,
  weights = c("mammen", "rademacher"), alpha = 0.05, seed = 42L)

cate_gates(fit, features = NULL, n_groups = 5L, ml_cate = "rust_lasso",
  resampling = c("two_way_kfold", "unit_kfold", "block_time_kfold"),
  n_folds = c(5L, 5L), n_boot = 2000L,
  weights = c("mammen", "rademacher"), alpha = 0.05, seed = 42L)

clan(gates, variables, data = NULL)
}
\arguments{
\item{fit}{Fitted \code{paneldml_plpr}, \code{paneldml_irm}, or \code{paneldml_lpdml} object.}
\item{moderators}{One-sided formula or numeric matrix of moderators.}
\item{center}{Logical; if \code{TRUE}, mean-centers moderators.}
\item{features}{Optional feature matrix or formula for ML CATE proxy estimation.}
\item{n_groups}{Number of sorted quantile groups.}
\item{ml_cate}{Learner specification for CATE proxy prediction.}
\item{resampling, n_folds}{Panel cross-fitting strategy and fold counts.}
\item{n_boot, weights, alpha, seed}{Simultaneous wild bootstrap parameters.}
\item{gates}{A fitted \code{paneldml_gates} object.}
\item{variables, data}{Character vector of variable names and optional source data frame for CLAN.}
}
\value{S3 objects of class \code{"paneldml_blp"}, \code{"paneldml_gates"}, or a summary data frame.}
