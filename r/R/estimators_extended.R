# r/R/estimators_extended.R

#' Partially Linear Panel Instrumental Variables (PLPIV)
#' @export
paneldml_plpiv <- function(data, y, d, x, z, unit_id, time_id,
                           fe = c(unit_id, time_id),
                           fe_strategy = c("within", "cre", "cre_twoway", "none"),
                           ml_y = "rust_lasso", ml_d = "rust_lasso", ml_z = "rust_lasso",
                           resampling = c("two_way_kfold", "unit_kfold", "block_time_kfold"),
                           k_unit = 5L, k_time = 5L, embargo = 0L,
                           cluster = unit_id, null_theta = 0, n_reps = 1L, seed = 42L) {
  fe_strategy <- match.arg(fe_strategy)
  resampling <- match.arg(resampling)
  x_mat <- as.matrix(data[, x, drop = FALSE]); storage.mode(x_mat) <- "double"
  z_mat <- as.matrix(data[, z, drop = FALSE]); storage.mode(z_mat) <- "double"
  u <- as.integer(as.factor(data[[unit_id]])) - 1L
  t <- as.integer(as.factor(data[[time_id]])) - 1L
  fe_list <- lapply(fe, function(col) as.integer(as.factor(data[[col]])) - 1L)
  cl_list <- lapply(cluster, function(col) as.integer(as.factor(data[[col]])) - 1L)
  res <- fit_plpiv_r(
    y = as.numeric(data[[y]]), d = as.numeric(data[[d]]),
    x = x_mat, z = z_mat, unit_id = u, time_id = t,
    fe_list = fe_list, cluster_list = cl_list,
    ml_y_cb = if (is.function(ml_y)) ml_y else NULL,
    ml_d_cb = if (is.function(ml_d)) ml_d else NULL,
    ml_z_cb = if (is.function(ml_z)) ml_z else NULL,
    config_list = list(
      fe_strategy = fe_strategy, resampling = resampling,
      k_unit = as.integer(k_unit), k_time = as.integer(k_time),
      embargo = as.integer(embargo), n_reps = as.integer(n_reps),
      null_theta = as.numeric(null_theta), seed = as.integer(seed),
      learner_y = if (is.character(ml_y)) ml_y else "rust_lasso",
      learner_d = if (is.character(ml_d)) ml_d else "rust_lasso",
      learner_z = if (is.character(ml_z)) ml_z else "rust_lasso"
    )
  )
  res$data <- data; res$unit_id <- u; res$time_id <- t; res$clusters <- cl_list; res$x_cols <- x
  structure(res, class = "paneldml_plpiv")
}

#' Interactive Regression Model (IRM) for Binary Treatments (ATE / ATT)
#' @export
paneldml_irm <- function(data, y, d, x, unit_id, time_id,
                         fe_strategy = c("cre", "none"),
                         estimand = c("ate", "att"),
                         ml_g0 = "rust_gbdt", ml_g1 = "rust_gbdt", ml_m = "rust_lasso",
                         resampling = c("unit_kfold", "two_way_kfold", "block_time_kfold"),
                         k_unit = 5L, k_time = 5L, embargo = 0L,
                         cluster = unit_id, trimming_threshold = 0.01,
                         normalize_ipw = TRUE, n_reps = 1L, seed = 42L) {
  fe_strategy <- match.arg(fe_strategy)
  estimand <- match.arg(estimand)
  resampling <- match.arg(resampling)
  x_mat <- as.matrix(data[, x, drop = FALSE]); storage.mode(x_mat) <- "double"
  u <- as.integer(as.factor(data[[unit_id]])) - 1L
  t <- as.integer(as.factor(data[[time_id]])) - 1L
  cl_list <- lapply(cluster, function(col) as.integer(as.factor(data[[col]])) - 1L)
  res <- fit_irm_r(
    y = as.numeric(data[[y]]), d = as.numeric(data[[d]]), x = x_mat,
    unit_id = u, time_id = t, cluster_list = cl_list,
    ml_g0_cb = if (is.function(ml_g0)) ml_g0 else NULL,
    ml_g1_cb = if (is.function(ml_g1)) ml_g1 else NULL,
    ml_m_cb  = if (is.function(ml_m))  ml_m  else NULL,
    config_list = list(
      fe_strategy = fe_strategy, estimand = estimand, resampling = resampling,
      k_unit = as.integer(k_unit), k_time = as.integer(k_time),
      embargo = as.integer(embargo), n_reps = as.integer(n_reps),
      trimming_threshold = as.numeric(trimming_threshold),
      normalize_ipw = isTRUE(normalize_ipw), seed = as.integer(seed),
      learner_g0 = if (is.character(ml_g0)) ml_g0 else "rust_gbdt",
      learner_g1 = if (is.character(ml_g1)) ml_g1 else "rust_gbdt",
      learner_m  = if (is.character(ml_m))  ml_m  else "rust_lasso"
    )
  )
  res$data <- data; res$unit_id <- u; res$time_id <- t; res$clusters <- cl_list; res$x_cols <- x
  structure(res, class = "paneldml_irm")
}

#' Staggered-Adoption Doubly Robust Event-Study DML
#' @export
paneldml_did <- function(data, y, d, x, unit_id, time_id, cohort_id,
                         control_group = c("not_yet_treated", "never_treated"),
                         min_event_time = -4L, max_event_time = 6L,
                         ml_m = "rust_lasso", ml_p = "rust_lasso",
                         k_unit_folds = 4L, n_boot = 1000L,
                         weights = c("mammen", "rademacher"),
                         alpha = 0.05, seed = 42L) {
  control_group <- match.arg(control_group)
  weights <- match.arg(weights)
  x_mat <- as.matrix(data[, x, drop = FALSE]); storage.mode(x_mat) <- "double"
  u <- as.integer(as.factor(data[[unit_id]])) - 1L
  t <- as.integer(as.factor(data[[time_id]])) - 1L
  g <- as.integer(data[[cohort_id]])
  res <- fit_staggered_did_r(
    y = as.numeric(data[[y]]), d = as.numeric(data[[d]]), x = x_mat,
    unit_id = u, time_id = t, cohort_id = g,
    ml_m_cb = if (is.function(ml_m)) ml_m else NULL,
    ml_p_cb = if (is.function(ml_p)) ml_p else NULL,
    config_list = list(
      control_group = control_group,
      min_event_time = as.integer(min_event_time),
      max_event_time = as.integer(max_event_time),
      k_unit_folds = as.integer(k_unit_folds),
      n_boot = as.integer(n_boot),
      weights = weights, alpha = as.numeric(alpha), seed = as.integer(seed),
      learner_m = if (is.character(ml_m)) ml_m else "rust_lasso",
      learner_p = if (is.character(ml_p)) ml_p else "rust_lasso"
    )
  )
  structure(res, class = "paneldml_did")
}

#' Dynamic Panel DML via Arellano-Bover Helmert Forward Orthogonal Deviations
#' @export
paneldml_abdml <- function(data, y, d, x, unit_id, time_id,
                           n_lags = 1L, include_lagged_y = FALSE,
                           absorb_time_fe = TRUE,
                           ml_y = "rust_lasso", ml_d = "rust_lasso", ml_z = "rust_lasso",
                           k_unit_folds = 5L, cluster = c(unit_id, time_id),
                           null_theta = 0, n_reps = 1L, seed = 42L) {
  x_mat <- as.matrix(data[, x, drop = FALSE]); storage.mode(x_mat) <- "double"
  u <- as.integer(as.factor(data[[unit_id]])) - 1L
  t <- as.integer(as.factor(data[[time_id]])) - 1L
  cl_list <- lapply(cluster, function(col) as.integer(as.factor(data[[col]])) - 1L)
  res <- fit_abdml_r(
    y = as.numeric(data[[y]]), d = as.numeric(data[[d]]), x = x_mat,
    unit_id = u, time_id = t, cluster_list = cl_list,
    ml_y_cb = if (is.function(ml_y)) ml_y else NULL,
    ml_d_cb = if (is.function(ml_d)) ml_d else NULL,
    ml_z_cb = if (is.function(ml_z)) ml_z else NULL,
    config_list = list(
      n_lags = as.integer(n_lags),
      include_lagged_y = isTRUE(include_lagged_y),
      absorb_time_fe = isTRUE(absorb_time_fe),
      k_unit_folds = as.integer(k_unit_folds),
      n_reps = as.integer(n_reps),
      null_theta = as.numeric(null_theta),
      seed = as.integer(seed),
      learner_y = if (is.character(ml_y)) ml_y else "rust_lasso",
      learner_d = if (is.character(ml_d)) ml_d else "rust_lasso",
      learner_z = if (is.character(ml_z)) ml_z else "rust_lasso"
    )
  )
  structure(res, class = "paneldml_abdml")
}

#' Zero-Preserving High-Dimensional Fixed Effects Poisson DML
#' @export
paneldml_ppml <- function(data, y, d, x, unit_id, time_id,
                          fe = c(unit_id, time_id),
                          ml_y = "rust_lasso", ml_d = "rust_lasso",
                          resampling = c("unit_kfold", "two_way_kfold", "block_time_kfold"),
                          k_unit = 5L, k_time = 5L, embargo = 0L,
                          cluster = c(unit_id, time_id), n_reps = 1L, seed = 42L) {
  resampling <- match.arg(resampling)
  x_mat <- as.matrix(data[, x, drop = FALSE]); storage.mode(x_mat) <- "double"
  u <- as.integer(as.factor(data[[unit_id]])) - 1L
  t <- as.integer(as.factor(data[[time_id]])) - 1L
  fe_list <- lapply(fe, function(col) as.integer(as.factor(data[[col]])) - 1L)
  cl_list <- lapply(cluster, function(col) as.integer(as.factor(data[[col]])) - 1L)
  res <- fit_ppml_r(
    y = as.numeric(data[[y]]), d = as.numeric(data[[d]]), x = x_mat,
    unit_id = u, time_id = t, fe_list = fe_list, cluster_list = cl_list,
    ml_y_cb = if (is.function(ml_y)) ml_y else NULL,
    ml_d_cb = if (is.function(ml_d)) ml_d else NULL,
    config_list = list(
      resampling = resampling, k_unit = as.integer(k_unit), k_time = as.integer(k_time),
      embargo = as.integer(embargo), n_reps = as.integer(n_reps), seed = as.integer(seed),
      learner_y = if (is.character(ml_y)) ml_y else "rust_lasso",
      learner_d = if (is.character(ml_d)) ml_d else "rust_lasso"
    )
  )
  structure(res, class = "paneldml_ppml")
}

#' Attrition-Robust Inverse Probability of Censoring Weighting Panel DML
#' @export
paneldml_ipcw <- function(data, y, d, x, observed, unit_id, time_id,
                          fe = c(unit_id, time_id),
                          fe_strategy = c("cre", "within", "cre_twoway", "none"),
                          ml_y = "rust_lasso", ml_d = "rust_lasso", ml_s = "rust_gbdt",
                          resampling = c("unit_kfold", "two_way_kfold", "block_time_kfold"),
                          k_unit = 5L, k_time = 5L, embargo = 0L, trimming_threshold = 0.05,
                          cluster = c(unit_id, time_id), n_reps = 1L, seed = 42L) {
  fe_strategy <- match.arg(fe_strategy)
  resampling <- match.arg(resampling)
  x_mat <- as.matrix(data[, x, drop = FALSE]); storage.mode(x_mat) <- "double"
  u <- as.integer(as.factor(data[[unit_id]])) - 1L
  t <- as.integer(as.factor(data[[time_id]])) - 1L
  fe_list <- lapply(fe, function(col) as.integer(as.factor(data[[col]])) - 1L)
  cl_list <- lapply(cluster, function(col) as.integer(as.factor(data[[col]])) - 1L)
  res <- fit_ipcw_r(
    y = as.numeric(data[[y]]), d = as.numeric(data[[d]]), x = x_mat,
    observed = as.integer(data[[observed]]),
    unit_id = u, time_id = t, fe_list = fe_list, cluster_list = cl_list,
    ml_y_cb = if (is.function(ml_y)) ml_y else NULL,
    ml_d_cb = if (is.function(ml_d)) ml_d else NULL,
    ml_s_cb = if (is.function(ml_s)) ml_s else NULL,
    config_list = list(
      fe_strategy = fe_strategy, resampling = resampling,
      k_unit = as.integer(k_unit), k_time = as.integer(k_time), embargo = as.integer(embargo),
      trimming_threshold = as.numeric(trimming_threshold),
      n_reps = as.integer(n_reps), seed = as.integer(seed),
      learner_y = if (is.character(ml_y)) ml_y else "rust_lasso",
      learner_d = if (is.character(ml_d)) ml_d else "rust_lasso",
      learner_s = if (is.character(ml_s)) ml_s else "rust_gbdt"
    )
  )
  structure(res, class = "paneldml_ipcw")
}

#' Spatial Haversine Conley (1999) Variance Estimator
#' @export
conley_vce <- function(fit, lat, lon, time_id = NULL, cutoff_km = 250) {
  conley_vce_r(
    scores = fit$scores,
    jacobian = fit$jacobian,
    lat = as.numeric(fit$data[[lat]]),
    lon = as.numeric(fit$data[[lon]]),
    time_id = if (is.null(time_id)) NULL else as.integer(as.factor(fit$data[[time_id]])) - 1L,
    cutoff_km = as.numeric(cutoff_km)
  )
}

#' Cameron-Miller Dyadic Network Clustering Variance Estimator
#' @export
dyadic_vce <- function(fit, origin_id, dest_id) {
  dyadic_vce_r(
    scores = fit$scores,
    jacobian = fit$jacobian,
    origin_id = as.integer(as.factor(fit$data[[origin_id]])) - 1L,
    dest_id = as.integer(as.factor(fit$data[[dest_id]])) - 1L
  )
}

#' Auditable Depth-2 Doubly Robust Counterfactual Policy Tree
#' @export
policy_tree <- function(fit, moderators, depth = 2L, unit_cost = 0, min_leaf_share = 0.10) {
  gamma <- if (!is.null(fit$pseudo_outcomes)) {
    as.numeric(fit$pseudo_outcomes)
  } else {
    den <- mean(fit$d_tilde^2)
    fit$theta + fit$d_tilde * (fit$y_tilde - fit$theta * fit$d_tilde) / max(den, 1e-12)
  }
  mod_mat <- as.matrix(fit$data[, moderators, drop = FALSE]); storage.mode(mod_mat) <- "double"
  fit_policy_tree_r(
    gamma = gamma,
    moderators = mod_mat,
    moderator_names = as.character(moderators),
    cluster_list = fit$clusters,
    depth = as.integer(depth),
    unit_cost = as.numeric(unit_cost),
    min_leaf_share = as.numeric(min_leaf_share)
  )
}
