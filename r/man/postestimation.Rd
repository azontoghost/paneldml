\name{postestimation}
\alias{postestimation}
\alias{wild_bootstrap}
\alias{ovb_sensitivity}
\alias{panel_diagnostics}
\title{Post-Estimation Inference, Sensitivity Bounds, and Diagnostics}
\description{
Multi-way wild cluster multiplier bootstraps, clustered omitted-variable bias
(OVB) sensitivity analysis (robustness values, benchmarking, and 2D contours),
and automated nuisance, AR(1), and Pesaran CD panel diagnostics.
}
\usage{
wild_bootstrap(object, n_boot = 2000L, weights = c("mammen", "rademacher"),
  level = 0.95, finite_sample_scale = TRUE, seed = 42L)

ovb_sensitivity(object, r2_y = 0.05, r2_d = 0.05, theta_null = 0,
  level = 0.95, horizon = 0L, benchmark = NULL, mult_y = 1, mult_d = 1,
  contour = FALSE, grid = c(0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3))

panel_diagnostics(object, horizon = 0L, max_cd_units = 1500L,
  min_overlap = 4L, z_threshold = 2.58, seed = 42L)
}
\arguments{
\item{object}{A fitted \code{paneldml_plpr} or \code{paneldml_lpdml} object.}
\item{n_boot}{Number of wild multiplier bootstrap draws.}
\item{weights}{Multiplier distribution (\code{"mammen"} or \code{"rademacher"}).}
\item{level}{Nominal confidence level.}
\item{finite_sample_scale}{Logical; apply finite-sample scaling.}
\item{seed}{Integer PRNG seed.}
\item{r2_y, r2_d}{Hypothesized partial R-squared values for omitted confounding.}
\item{theta_null}{Null hypothesis value for robustness bounds.}
\item{benchmark, mult_y, mult_d}{Optional benchmark variable names and scaling multipliers.}
\item{contour, grid}{Logical contour flag and grid of R-squared values.}
\item{horizon, max_cd_units, min_overlap, z_threshold}{Diagnostic settings for local projections and Pesaran CD.}
}
\value{Structured S3 post-estimation objects with \code{print}, \code{summary}, and \code{plot} methods.}
