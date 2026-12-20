# r/R/postestimation.R

# ---------------------------------------------------------------------------
# 1. Multi-Way Wild Cluster Multiplier Bootstrap
# ---------------------------------------------------------------------------

#' Multi-Way Wild Cluster Multiplier Bootstrap After paneldml
#'
#' Computes pointwise and simultaneous uniform confidence bands via additive
#' multi-way wild cluster multipliers without refitting machine learning models.
#'
#' @param object A fitted `paneldml_plpr`, `paneldml_lpdml`, `paneldml_irm`, or
#'   `paneldml_plpiv` object.
#' @param n_boot Number of bootstrap replications (default `2000L`).
#' @param weights Wild multiplier distribution: `"mammen"` (default) or `"rademacher"`.
#' @param level Nominal confidence level (default `0.95`).
#' @param finite_sample_scale Logical; apply `G_c / (G_c - 1)` cluster scaling (default `TRUE`).
#' @param seed Deterministic `ChaCha8Rng` integer seed (default `42L`).
#' @return An S3 object of class `"paneldml_bootstrap"`.
#' @export
wild_bootstrap <- function(
    object,
    n_boot = 2000L,
    weights = c("mammen", "rademacher"),
    level = 0.95,
    finite_sample_scale = TRUE,
    seed = 42L
) {
  weights <- match.arg(weights)
  n_boot <- as.integer(n_boot)
  if (is.na(n_boot) || n_boot < 10L) {
    stop("`n_boot` must be an integer of at least 10.", call. = FALSE)
  }
  if (level <= 0 || level >= 1) {
    stop("`level` must lie strictly between 0 and 1.", call. = FALSE)
  }

  alpha <- 1.0 - level

  if (inherits(object, "paneldml_lpdml")) {
    inf_mat <- object$raw$influence
    theta_vec <- as.double(object$horizons$theta)
    se_vec <- as.double(object$horizons$se)
    param_names <- paste0("h=", object$horizons$horizon)
    clusters <- object$clusters
  } else {
    st <- extract_postest_state_r(object, horizon = 0L)
    n <- length(st$scores)
    denom <- -as.double(n) * as.double(st$jacobian)
    inf_mat <- matrix(st$scores / denom, nrow = n, ncol = 1L)
    theta_vec <- as.double(st$theta)
    se_vec <- as.double(st$se)
    param_names <- st$param_name
    clusters <- st$clusters
  }

  storage.mode(inf_mat) <- "double"
  raw <- wild_bootstrap_r(
    influence = inf_mat,
    theta = theta_vec,
    se = se_vec,
    cluster_list = clusters,
    n_boot = n_boot,
    weights = weights,
    alpha = as.double(alpha),
    finite_sample_scale = isTRUE(finite_sample_scale),
    seed = as.integer(seed)
  )

  tbl <- data.frame(
    term = param_names,
    estimate = theta_vec,
    se = se_vec,
    pt_lower = as.double(raw$pt_lower),
    pt_upper = as.double(raw$pt_upper),
    sim_lower = as.double(raw$sim_lower),
    sim_upper = as.double(raw$sim_upper),
    stringsAsFactors = FALSE
  )

  structure(
    list(
      table = tbl,
      theta = stats::setNames(theta_vec, param_names),
      se = stats::setNames(se_vec, param_names),
      pt_lower = as.double(raw$pt_lower),
      pt_upper = as.double(raw$pt_upper),
      sim_lower = as.double(raw$sim_lower),
      sim_upper = as.double(raw$sim_upper),
      crit_pointwise = as.double(raw$crit_pointwise),
      crit_simultaneous = as.double(raw$crit_simultaneous),
      joint_p_value = as.double(raw$joint_p_value),
      n_boot = n_boot,
      weights = weights,
      level = level,
      call = match.call()
    ),
    class = "paneldml_bootstrap"
  )
}

#' @export
confint.paneldml_bootstrap <- function(object, parm, level = 0.95, type = c("simultaneous", "pointwise"), ...) {
  type <- match.arg(type)
  tbl <- object$table
  mat <- if (type == "simultaneous") {
    cbind(tbl$sim_lower, tbl$sim_upper)
  } else {
    cbind(tbl$pt_lower, tbl$pt_upper)
  }
  rownames(mat) <- tbl$term
  colnames(mat) <- sprintf("%.1f %%", 100 * c((1 - object$level) / 2, 1 - (1 - object$level) / 2))
  if (!missing(parm)) {
    mat <- mat[parm, , drop = FALSE]
  }
  mat
}

#' @export
summary.paneldml_bootstrap <- function(object, ...) {
  structure(object, class = "summary.paneldml_bootstrap")
}

#' @export
print.summary.paneldml_bootstrap <- function(x, digits = 4L, ...) {
  lvl <- round(100 * x$level)
  cat(sprintf("PanelDML Multi-Way Wild Cluster Bootstrap (%s, B = %d)\n", x$weights, x$n_boot))
  cat(sprintf("Simultaneous sup-t crit: %.4f | Joint p-value: %.4f\n\n",
              x$crit_simultaneous, x$joint_p_value))
  tbl <- x$table
  num_cols <- setdiff(names(tbl), "term")
  tbl[num_cols] <- lapply(tbl[num_cols], round, digits = digits)
  names(tbl)[names(tbl) == "pt_lower"]  <- sprintf("pt_%d_lo", lvl)
  names(tbl)[names(tbl) == "pt_upper"]  <- sprintf("pt_%d_hi", lvl)
  names(tbl)[names(tbl) == "sim_lower"] <- sprintf("sim_%d_lo", lvl)
  names(tbl)[names(tbl) == "sim_upper"] <- sprintf("sim_%d_hi", lvl)
  print(tbl, row.names = FALSE)
  invisible(x)
}

#' @export
print.paneldml_bootstrap <- function(x, ...) {
  print(summary(x), ...)
}

# ---------------------------------------------------------------------------
# 2. Panel Omitted Variable Bias (OVB) Sensitivity Bounds
# ---------------------------------------------------------------------------

#' Panel Omitted Variable Bias (OVB) Sensitivity Analysis
#'
#' Implements Chernozhukov et al. (2022) nonparametric OVB bounds, multi-way
#' clustered bound confidence intervals, Robustness Values (`RV`, `RV_alpha`),
#' observed-covariate benchmarking, and 2D sensitivity contour surfaces.
#'
#' @param object A fitted `paneldml_plpr` or `paneldml_lpdml` object.
#' @param r2_y Hypothesized partial R-squared of unobserved confounders with
#'   residual outcome (in `[0, 1)`, default `0.05`).
#' @param r2_d Hypothesized partial R-squared of unobserved confounders with
#'   residual treatment (in `[0, 1)`, default `0.05`).
#' @param theta_null Null hypothesis value for Robustness Values (default `0.0`).
#' @param level Nominal confidence level for clustered bound intervals (default `0.95`).
#' @param horizon Target lead horizon (0-based) when `object` is a `paneldml_lpdml` fit.
#' @param benchmark Optional character vector of control variable names in `object`
#'   used to calibrate confounding strength via restricted residual refitting.
#' @param mult_y Multiplier on benchmark outcome partial R-squared (default `1.0`).
#' @param mult_d Multiplier on benchmark treatment partial R-squared (default `1.0`).
#' @param contour Logical; precompute 2D contour grid over `grid x grid` (default `FALSE`).
#' @param grid Numeric vector of ascending values in `[0, 1)` for contour plotting.
#' @return An S3 object of class `"paneldml_sensitivity"`.
#' @export
ovb_sensitivity <- function(
    object,
    r2_y = 0.05,
    r2_d = 0.05,
    theta_null = 0.0,
    level = 0.95,
    horizon = 0L,
    benchmark = NULL,
    mult_y = 1.0,
    mult_d = 1.0,
    contour = FALSE,
    grid = c(0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
) {
  if (!inherits(object, c("paneldml_plpr", "paneldml_lpdml"))) {
    stop("`ovb_sensitivity()` supports `paneldml_plpr` and `paneldml_lpdml` fits.", call. = FALSE)
  }
  if (r2_y < 0 || r2_y >= 1 || r2_d < 0 || r2_d >= 1) {
    stop("`r2_y` and `r2_d` must lie in [0, 1).", call. = FALSE)
  }
  if (level <= 0 || level >= 1) {
    stop("`level` must lie strictly between 0 and 1.", call. = FALSE)
  }

  alpha <- 1.0 - level
  st <- extract_postest_state_r(object, horizon = as.integer(horizon))

  bench_r2_y <- NA_real_
  bench_r2_d <- NA_real_
  eff_r2_y <- as.double(r2_y)
  eff_r2_d <- as.double(r2_d)

  if (!is.null(benchmark)) {
    if (!inherits(object, "paneldml_plpr")) {
      stop("`benchmark` refitting is currently supported for `paneldml_plpr` fits.", call. = FALSE)
    }
    if (!all(benchmark %in% object$x_terms)) {
      missing_v <- setdiff(benchmark, object$x_terms)
      stop(sprintf("Benchmark variable(s) not in model controls: %s", paste(missing_v, collapse = ", ")),
           call. = FALSE)
    }
    keep_x <- setdiff(object$x_terms, benchmark)
    if (length(keep_x) == 0L) {
      stop("Cannot drop all controls when benchmarking OVB.", call. = FALSE)
    }

    # Refit restricted PLPR excluding benchmark covariates under identical settings
    parsed <- parse_paneldml_formula(object$formula)
    fe_part <- if (length(parsed$fe_terms) > 0L) paste(" |", paste(parsed$fe_terms, collapse = " + ")) else ""
    rest_fml <- stats::as.formula(sprintf(
      "%s ~ %s | %s%s",
      parsed$y_var, parsed$d_var, paste(keep_x, collapse = " + "), fe_part
    ))
    rest_call <- object$call
    rest_call$formula <- rest_fml
    rest_call$data <- object$data[object$source_rows, , drop = FALSE]
    rest_fit <- eval(rest_call, envir = parent.frame())

    raw <- ovb_sensitivity_benchmark_r(
      y_tilde_full = st$y_tilde,
      d_tilde_full = st$d_tilde,
      y_tilde_rest = as.double(rest_fit$raw$y_tilde),
      d_tilde_rest = as.double(rest_fit$raw$d_tilde),
      cluster_list = st$clusters,
      mult_y = as.double(mult_y),
      mult_d = as.double(mult_d),
      theta_null = as.double(theta_null),
      alpha = as.double(alpha)
    )
    bench_r2_y <- as.double(raw$bench_r2_y)
    bench_r2_d <- as.double(raw$bench_r2_d)
    eff_r2_y <- as.double(raw$calibrated_r2_y)
    eff_r2_d <- as.double(raw$calibrated_r2_d)
  } else {
    raw <- ovb_sensitivity_r(
      y_tilde = st$y_tilde,
      d_tilde = st$d_tilde,
      cluster_list = st$clusters,
      r2_y = eff_r2_y,
      r2_d = eff_r2_d,
      theta_null = as.double(theta_null),
      alpha = as.double(alpha)
    )
  }

  contour_df <- NULL
  if (isTRUE(contour)) {
    contour_df <- compute_ovb_contour_df_r(
      y_tilde = st$y_tilde,
      d_tilde = st$d_tilde,
      clusters = st$clusters,
      grid = grid,
      theta_null = theta_null,
      alpha = alpha
    )
  }

  z_crit <- stats::qnorm(1.0 - alpha / 2.0)
  tbl <- data.frame(
    quantity = c("Short Model", "Lower Bound", "Upper Bound"),
    estimate = c(raw$theta_short, raw$bound_lower, raw$bound_upper),
    se = c(raw$se_short, raw$se_lower, raw$se_upper),
    ci_lower = c(raw$theta_short - z_crit * raw$se_short, raw$ci_lower, NA_real_),
    ci_upper = c(raw$theta_short + z_crit * raw$se_short, NA_real_, raw$ci_upper),
    stringsAsFactors = FALSE
  )

  structure(
    list(
      theta_short = as.double(raw$theta_short),
      se_short = as.double(raw$se_short),
      sensitivity_scale = as.double(raw$sensitivity_scale),
      max_bias = as.double(raw$max_bias),
      bound_lower = as.double(raw$bound_lower),
      bound_upper = as.double(raw$bound_upper),
      se_lower = as.double(raw$se_lower),
      se_upper = as.double(raw$se_upper),
      ci_lower = as.double(raw$ci_lower),
      ci_upper = as.double(raw$ci_upper),
      robustness_value = as.double(raw$robustness_value),
      robustness_value_alpha = as.double(raw$robustness_value_alpha),
      r2_y = eff_r2_y,
      r2_d = eff_r2_d,
      theta_null = as.double(theta_null),
      level = level,
      horizon = as.integer(horizon),
      benchmark = benchmark,
      mult_y = as.double(mult_y),
      mult_d = as.double(mult_d),
      bench_r2_y = bench_r2_y,
      bench_r2_d = bench_r2_d,
      table = tbl,
      contour_df = contour_df,
      .cache = list(y_tilde = st$y_tilde, d_tilde = st$d_tilde, clusters = st$clusters),
      call = match.call()
    ),
    class = "paneldml_sensitivity"
  )
}

#' @export
summary.paneldml_sensitivity <- function(object, ...) {
  structure(object, class = "summary.paneldml_sensitivity")
}

#' @export
print.summary.paneldml_sensitivity <- function(x, digits = 4L, ...) {
  cat("PanelDML Omitted Variable Bias Sensitivity (Chernozhukov et al., 2022)\n")
  if (!is.null(x$benchmark)) {
    cat(sprintf(
      "Benchmark: %s (mult_y = %.2f, mult_d = %.2f) | Raw partial R2: Y = %.4f, D = %.4f\n",
      paste(x$benchmark, collapse = ", "), x$mult_y, x$mult_d, x$bench_r2_y, x$bench_r2_d
    ))
  }
  cat(sprintf(
    "Evaluated confounding: R2_Y = %.4f, R2_D = %.4f | Null theta_0 = %.4f\n\n",
    x$r2_y, x$r2_d, x$theta_null
  ))

  tbl <- x$table
  num_cols <- setdiff(names(tbl), "quantity")
  tbl[num_cols] <- lapply(tbl[num_cols], round, digits = digits)
  print(tbl, row.names = FALSE)

  cat(sprintf(
    "\nSensitivity scale (S): %.5f | Max |bias|: %.5f\n",
    x$sensitivity_scale, x$max_bias
  ))
  cat(sprintf(
    "Robustness Value (RV): %.4f  | Adjusted RV (RV_alpha, %d%%): %.4f\n",
    x$robustness_value, round(100 * x$level), x$robustness_value_alpha
  ))
  invisible(x)
}

#' @export
print.paneldml_sensitivity <- function(x, ...) {
  print(summary(x), ...)
}

#' Plot 2D Panel OVB Sensitivity Contour Surface
#'
#' Draws contour lines of the identified-set bound moving toward `theta_null`
#' across `(R2_D, R2_Y)` with the critical zero-effect boundary highlighted.
#'
#' @param x A `paneldml_sensitivity` object.
#' @param grid Numeric grid in `[0, 1)` used if `x$contour_df` was not precomputed.
#' @param which Plot `"point"` (bound moving toward null, default) or `"ci"`
#'   (clustered confidence limit moving toward null).
#' @param title Optional character title.
#' @return A `ggplot2` object.
#' @export
plot.paneldml_sensitivity <- function(
    x,
    grid = seq(0, 0.35, length.out = 25L),
    which = c("point", "ci"),
    title = NULL,
    ...
) {
  if (!requireNamespace("ggplot2", quietly = TRUE)) {
    stop("Package 'ggplot2' is required for plotting.", call. = FALSE)
  }
  which <- match.arg(which)

  cdf <- if (!is.null(x$contour_df)) {
    x$contour_df
  } else {
    compute_ovb_contour_df_r(
      y_tilde = x$.cache$y_tilde,
      d_tilde = x$.cache$d_tilde,
      clusters = x$.cache$clusters,
      grid = grid,
      theta_null = x$theta_null,
      alpha = 1.0 - x$level
    )
  }

  toward_null_pos <- x$theta_short >= x$theta_null
  cdf$z_val <- if (which == "point") {
    if (toward_null_pos) cdf$bound_lower else cdf$bound_upper
  } else {
    if (toward_null_pos) cdf$ci_lower else cdf$ci_upper
  }

  ttl <- if (is.null(title)) {
    sprintf("Panel OVB Sensitivity Contour (RV = %.3f, RV_alpha = %.3f)",
            x$robustness_value, x$robustness_value_alpha)
  } else {
    title
  }

  eval_pt <- data.frame(r2_d = x$r2_d, r2_y = x$r2_y)

  ggplot2::ggplot(cdf, ggplot2::aes(x = .data$r2_d, y = .data$r2_y, z = .data$z_val)) +
    ggplot2::geom_contour_filled(bins = 10L, alpha = 0.78) +
    ggplot2::geom_contour(breaks = x$theta_null, color = "#b22222", linewidth = 1.0, linetype = "dashed") +
    ggplot2::geom_point(
      data = eval_pt,
      mapping = ggplot2::aes(x = .data$r2_d, y = .data$r2_y),
      inherit.aes = FALSE,
      color = "#b22222", shape = 18, size = 3.5
    ) +
    ggplot2::labs(
      title = ttl,
      subtitle = sprintf("Dashed red curve: %s crosses null theta_0 = %.3f",
                         if (which == "point") "identified bound" else "clustered CI",
                         x$theta_null),
      x = expression("Confounding with Treatment (Partial " * R[D]^2 * ")"),
      y = expression("Confounding with Outcome (Partial " * R[Y]^2 * ")"),
      fill = if (which == "point") "Bound" else "Clustered CI"
    ) +
    ggplot2::theme_minimal(base_size = 11)
}

# ---------------------------------------------------------------------------
# 3. Nuisance Orthogonalization, AR(1), and Pesaran CD Diagnostics
# ---------------------------------------------------------------------------

#' Panel Nuisance Orthogonalization and Dependence Diagnostics
#'
#' Audits out-of-fold nuisance R-squared and treatment leverage, empirical
#' Neyman-orthogonality balance, within-unit AR(1) serial correlation, and
#' parallel Pesaran (2004/2015) cross-sectional dependence tests.
#'
#' @param object A fitted `paneldml_plpr` or `paneldml_lpdml` object.
#' @param horizon Target lead horizon (0-based) when `object` is a `paneldml_lpdml` fit.
#' @param max_cd_units Maximum units evaluated in pairwise Pesaran CD before
#'   deterministic subsampling (default `1500L`).
#' @param min_overlap Minimum overlapping calendar periods per unit pair (default `4L`).
#' @param z_threshold Absolute z/t threshold triggering actionable alerts (default `2.58`).
#' @param seed Deterministic `ChaCha8Rng` seed for Pesaran CD subsampling (default `42L`).
#' @return An S3 object of class `"paneldml_diagnostics"`.
#' @export
panel_diagnostics <- function(
    object,
    horizon = 0L,
    max_cd_units = 1500L,
    min_overlap = 4L,
    z_threshold = 2.58,
    seed = 42L
) {
  if (!inherits(object, c("paneldml_plpr", "paneldml_lpdml"))) {
    stop("`panel_diagnostics()` supports `paneldml_plpr` and `paneldml_lpdml` fits.", call. = FALSE)
  }

  st <- extract_postest_state_r(object, horizon = as.integer(horizon))

  raw <- panel_diagnostics_r(
    y = st$y_eval,
    d = st$d_eval,
    y_hat = st$y_hat,
    d_hat = st$d_hat,
    theta = as.double(st$theta),
    unit_id = st$unit_id,
    time_id = st$time_id,
    max_cd_units = as.integer(max_cd_units),
    min_overlap = as.integer(min_overlap),
    z_threshold = as.double(z_threshold),
    seed = as.integer(seed)
  )

  recs <- as.character(raw$recommendations)
  summary_df <- data.frame(
    check = c(
      "Orthogonality: Corr(d_tilde, m_hat)",
      "Orthogonality: Corr(d_tilde, l_hat)",
      "Within-unit AR(1): d_tilde",
      "Within-unit AR(1): eps_hat",
      "Pesaran CD: d_tilde",
      "Pesaran CD: eps_hat"
    ),
    metric = c(
      raw$orthogonality$corr_d_tilde_m_hat,
      raw$orthogonality$corr_d_tilde_l_hat,
      raw$ar1_treatment$ar1_coef,
      raw$ar1_outcome_eps$ar1_coef,
      raw$cd_treatment$mean_pair_corr,
      raw$cd_outcome_eps$mean_pair_corr
    ),
    statistic = c(
      raw$orthogonality$t_stat_d_m_hat,
      raw$orthogonality$t_stat_d_l_hat,
      raw$ar1_treatment$t_stat,
      raw$ar1_outcome_eps$t_stat,
      raw$cd_treatment$cd_stat,
      raw$cd_outcome_eps$cd_stat
    ),
    p_value = c(
      2.0 * stats::pnorm(-abs(raw$orthogonality$t_stat_d_m_hat)),
      2.0 * stats::pnorm(-abs(raw$orthogonality$t_stat_d_l_hat)),
      2.0 * stats::pnorm(-abs(raw$ar1_treatment$t_stat)),
      2.0 * stats::pnorm(-abs(raw$ar1_outcome_eps$t_stat)),
      raw$cd_treatment$p_value,
      raw$cd_outcome_eps$p_value
    ),
    stringsAsFactors = FALSE
  )

  structure(
    list(
      fit = raw$fit,
      orthogonality = raw$orthogonality,
      ar1_treatment = raw$ar1_treatment,
      ar1_outcome_eps = raw$ar1_outcome_eps,
      cd_treatment = raw$cd_treatment,
      cd_outcome_eps = raw$cd_outcome_eps,
      recommendations = recs,
      summary_table = summary_df,
      z_threshold = as.double(z_threshold),
      horizon = as.integer(horizon),
      fe_strategy = object$fe_strategy,
      resampling = object$resampling,
      call = match.call()
    ),
    class = "paneldml_diagnostics"
  )
}

#' @export
summary.paneldml_diagnostics <- function(object, ...) {
  structure(object, class = "summary.paneldml_diagnostics")
}

#' @export
print.summary.paneldml_diagnostics <- function(x, digits = 4L, ...) {
  cat(sprintf("PanelDML Orthogonalization & Dependence Diagnostics (%s | %s)\n",
              toupper(x$fe_strategy), x$resampling))
  cat(sprintf(
    "Nuisance Fit   : R2_Y = %.4f (RMSE = %.4f) | R2_D = %.4f (RMSE = %.4f)\n",
    x$fit$r2_y, x$fit$rmse_y, x$fit$r2_d, x$fit$rmse_d
  ))
  cat(sprintf(
    "Identification : Remaining Var(d_tilde)/Var(D) = %.2f%% | Max Leverage = %.2f%%\n\n",
    100 * x$fit$remaining_d_variance_share, 100 * x$fit$max_treatment_leverage
  ))

  tbl <- x$summary_table
  tbl[, c("metric", "statistic", "p_value")] <- lapply(
    tbl[, c("metric", "statistic", "p_value")], round, digits = digits
  )
  print(tbl, row.names = FALSE)

  cat("\nDiagnostic Alerts:\n")
  if (length(x$recommendations) == 0L) {
    cat("  [OK] All nuisance orthogonalization and panel dependence checks passed.\n")
  } else {
    for (msg in x$recommendations) {
      cat(sprintf("  [!] %s\n", msg))
    }
  }
  invisible(x)
}

#' @export
print.paneldml_diagnostics <- function(x, ...) {
  print(summary(x), ...)
}

#' Plot Standardized Panel Diagnostic Statistics Against Alert Threshold
#'
#' @param x A `paneldml_diagnostics` object.
#' @param title Optional character title.
#' @return A `ggplot2` object.
#' @export
plot.paneldml_diagnostics <- function(x, title = NULL, ...) {
  if (!requireNamespace("ggplot2", quietly = TRUE)) {
    stop("Package 'ggplot2' is required for plotting.", call. = FALSE)
  }

  df <- x$summary_table
  df$abs_stat <- abs(df$statistic)
  df$flagged <- ifelse(df$abs_stat > x$z_threshold, "Flagged", "Pass")
  df$check <- factor(df$check, levels = rev(df$check))

  ttl <- if (is.null(title)) {
    sprintf("Panel Dependence & Orthogonality Audit (Threshold |z| = %.2f)", x$z_threshold)
  } else {
    title
  }

  ggplot2::ggplot(df, ggplot2::aes(x = .data$abs_stat, y = .data$check, fill = .data$flagged)) +
    ggplot2::geom_col(width = 0.62) +
    ggplot2::geom_vline(xintercept = x$z_threshold, linetype = "dashed", color = "#b22222", linewidth = 0.75) +
    ggplot2::scale_fill_manual(
      name = NULL,
      values = c("Pass" = "#1f4e79", "Flagged" = "#b22222")
    ) +
    ggplot2::labs(
      title = ttl,
      x = "Absolute Test Statistic (|t| or |Pesaran CD|)",
      y = NULL
    ) +
    ggplot2::theme_minimal(base_size = 11) +
    ggplot2::theme(legend.position = "bottom", panel.grid.minor = ggplot2::element_blank())
}

# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------

#' @keywords internal
extract_postest_state_r <- function(object, horizon = 0L) {
  if (inherits(object, "paneldml_lpdml")) {
    idx <- as.integer(horizon) + 1L
    if (idx < 1L || idx > nrow(object$horizons)) {
      stop(sprintf("`horizon` must lie in 0..%d.", object$max_horizon), call. = FALSE)
    }
    st <- object$raw$horizons[[idx]]
    return(list(
      theta = object$horizons$theta[idx],
      se = object$horizons$se[idx],
      param_name = paste0("h=", horizon),
      y_eval = as.double(st$y_eval),
      d_eval = as.double(st$d_eval),
      y_hat = as.double(st$y_hat),
      d_hat = as.double(st$d_hat),
      y_tilde = as.double(st$y_tilde),
      d_tilde = as.double(st$d_tilde),
      scores = as.double(st$scores),
      jacobian = as.double(st$jacobian),
      unit_id = as.integer(st$unit_id),
      time_id = as.integer(st$time_id),
      clusters = st$clusters
    ))
  }

  if (inherits(object, c("paneldml_plpr", "paneldml_irm", "paneldml_plpiv"))) {
    y_eval <- as.double(object$data[[object$outcome]][object$source_rows])
    d_eval <- as.double(object$data[[object$treatment]][object$source_rows])
    y_tilde <- if (!is.null(object$raw$y_tilde)) as.double(object$raw$y_tilde) else NULL
    d_tilde <- if (!is.null(object$raw$d_tilde)) as.double(object$raw$d_tilde) else NULL
    y_hat <- if (!is.null(object$raw$y_hat)) as.double(object$raw$y_hat) else if (!is.null(y_tilde)) y_eval - y_tilde else NULL
    d_hat <- if (!is.null(object$raw$d_hat)) as.double(object$raw$d_hat) else if (!is.null(d_tilde)) d_eval - d_tilde else NULL

    return(list(
      theta = object$theta,
      se = object$se,
      param_name = object$treatment,
      y_eval = y_eval,
      d_eval = d_eval,
      y_hat = y_hat,
      d_hat = d_hat,
      y_tilde = y_tilde,
      d_tilde = d_tilde,
      scores = as.double(object$raw$scores),
      jacobian = as.double(object$raw$jacobian),
      unit_id = object$unit_id,
      time_id = object$time_id,
      clusters = object$clusters
    ))
  }

  stop("Unsupported `paneldml` model object.", call. = FALSE)
}

#' @keywords internal
compute_ovb_contour_df_r <- function(y_tilde, d_tilde, clusters, grid, theta_null, alpha) {
  grid <- as.double(grid)
  if (any(grid < 0 | grid >= 1)) {
    stop("All `grid` values must lie in [0, 1).", call. = FALSE)
  }
  mat <- ovb_sensitivity_contour_r(
    y_tilde = y_tilde,
    d_tilde = d_tilde,
    cluster_list = clusters,
    grid_y = grid,
    grid_d = grid,
    theta_null = as.double(theta_null),
    alpha = as.double(alpha)
  )
  df <- as.data.frame(mat)
  names(df) <- c("r2_y", "r2_d", "max_bias", "bound_lower", "bound_upper", "ci_lower", "ci_upper")
  df
}
