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
cate_blp(model, moderators, data = model$data, center_moderators = TRUE,
  n_boot = 2000L, weights = c("mammen", "rademacher"), alpha = 0.05,
  seed = 42L)

cate_gates(model, features = model$x_cols, data = model$data,
  learner = "rust_lasso", n_groups = 5L, n_folds = 5L,
  resampling = c("unit_kfold", "block_time_kfold", "two_way_kfold"),
  n_boot = 2000L, weights = c("mammen", "rademacher"), alpha = 0.05,
  seed = 42L)

clan(gates, variables, data = gates$data,
  groups = c(1L, length(gates$group_gamma)))
}
\arguments{
\item{model}{Fitted \code{paneldml_plpr} or \code{paneldml_irm} object.}
\item{moderators}{One-sided formula or numeric matrix of moderators.}
\item{center_moderators}{Logical; if \code{TRUE}, mean-centers moderators.}
\item{features}{Optional feature matrix or formula for ML CATE proxy estimation.}
\item{n_groups}{Number of sorted quantile groups.}
\item{learner}{Learner specification for CATE proxy prediction.}
\item{resampling, n_folds}{Panel cross-fitting strategy and fold count.}
\item{n_boot, weights, alpha, seed}{Simultaneous wild bootstrap parameters.}
\item{gates}{A fitted \code{paneldml_cate_gates} object.}
\item{variables, data}{Character vector of variable names and optional source data frame.}
\item{groups}{Length-2 integer vector of quantile group indices to compare.}
}
\value{S3 objects of class \code{"paneldml_cate_blp"}, \code{"paneldml_cate_gates"}, or a summary data frame.}
