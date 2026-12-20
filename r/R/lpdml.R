# r/R/lpdml.R

#' Dynamic Local Projection Double Machine Learning (LPDML)
#'
#' Estimates dynamic impulse response functions across horizons `0..max_horizon`
#' using panel-native DML with automatic horizon-safe embargoes and simultaneous
#' multi-way wild cluster uniform confidence bands.
#'
#' @param formula Three-part formula `y ~ d | x1 + x2 | fe1 + fe2^fe3`.
#' @param data A `data.frame`, `data.table`, or `tibble`.
#' @param id Optional character vector `c("unit_col", "time_col")`. Inferred from
#'   the first two main FE terms when `NULL`.
#' @param fe_strategy One of `"cre"`, `"within"`, `"cre_twoway"`, `"ife"`, or `"none"`.
#' @param max_horizon Non-negative integer maximum lead horizon `H` (default `4L`).
#' @param outcome_spec Horizon outcome transformation: `"long_difference"`
#'   (`Y_{i,t+h} - Y_{i,t-1}`, default) or `"level"` (`Y_{i,t+h}`).
#' @param auto_horizon_embargo Logical; automatically widen time-block embargo to
#'   at least `h + 1` periods at horizon `h` (default `TRUE`).
#' @param ml_y `"rust_lasso"`, `"rust_elasticnet"`, an `mlr3` `LearnerRegr`, or a
#'   list of `mlr3` learners for SuperLearner stacking.
#' @param ml_d Same specification as `ml_y` for the treatment nuisance model.
#' @param resampling One of `"two_way_kfold"`, `"unit_kfold"`, or `"block_time_kfold"`.
#' @param n_folds Integer scalar or length-2 integer vector `c(k_unit, k_time)`.
#' @param embargo Baseline integer embargo buffer around time blocks (default `0L`).
#' @param vce One of `"cluster"`, `"driscoll_kraay"`, or `"newey_west"`.
#' @param cluster Optional character vector of cluster variable names (supports
#'   `"a:b"` or `"a^b"` interactions).
#' @param n_reps Number of repeated cross-fitting splits (default `1L`).
#' @param n_boot Number of multi-way wild cluster bootstrap replications (default `2000L`).
#' @param weights Wild bootstrap multiplier distribution: `"mammen"` (default) or
#'   `"rademacher"`.
#' @param level Nominal confidence level for pointwise and simultaneous bands (default `0.95`).
#' @param seed Deterministic `ChaCha8Rng` integer seed (default `42L`).
#' @return An S3 object of class `"paneldml_lpdml"`.
#' @export
lpdml <- function(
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
) {
  fe_strategy <- match.arg(fe_strategy)
  outcome_spec <- match.arg(outcome_spec)
  resampling <- match.arg(resampling)
  vce <- match.arg(vce)
  weights <- match.arg(weights)

  max_horizon <- as.integer(max_horizon)
  if (is.na(max_horizon) || max_horizon < 0L) {
    stop("`max_horizon` must be a non-negative integer.", call. = FALSE)
  }
  if (level <= 0 || level >= 1) {
    stop("`level` must lie strictly between 0 and 1.", call. = FALSE)
  }

  df <- as.data.frame(data)
  parsed <- parse_paneldml_formula(formula)

  if (is.null(id)) {
    main_fes <- parsed$fe_terms[!grepl("[:^]", parsed$fe_terms)]
    if (length(main_fes) < 2L) {
      stop("Provide `id = c('unit', 'time')` or specify at least two main FE terms in `formula`.", call. = FALSE)
    }
    id <- main_fes[1:2]
  }
  stopifnot(length(id) == 2L, all(id %in% names(df)))

  x_fml <- stats::as.formula(paste("~ 0 +", paste(parsed$x_terms, collapse = " + ")))
  mf_vars <- unique(c(parsed$y_var, parsed$d_var, all.vars(x_fml), id, all.vars(parsed$fe_fml), cluster))
  mf_vars <- mf_vars[mf_vars %in% names(df)]

  complete_mask <- stats::complete.cases(df[, mf_vars, drop = FALSE])
  source_rows <- which(complete_mask)
  df_clean <- df[source_rows, , drop = FALSE]
  if (nrow(df_clean) < 4L) {
    stop("Fewer than 4 complete observations remain after dropping missing values.", call. = FALSE)
  }

  y_vec <- as.double(df_clean[[parsed$y_var]])
  d_vec <- as.double(df_clean[[parsed$d_var]])
  x_mat <- stats::model.matrix(x_fml, data = df_clean)
  storage.mode(x_mat) <- "double"

  unit_codes <- encode_r_factor_zero_based(df_clean[[id[1L]]])
  # Preserve exact integer calendar spacing when time column is integer/numeric.
  time_raw <- df_clean[[id[2L]]]
  time_codes <- if (is.numeric(time_raw) && all(time_raw == floor(time_raw))) {
    as.integer(time_raw - min(time_raw))
  } else {
    encode_r_factor_zero_based(time_raw)
  }

  fe_list <- lapply(parsed$fe_terms, function(term) encode_r_interaction(df_clean, term))
  cl_terms <- if (is.null(cluster)) id[1L] else cluster
  cluster_list <- lapply(cl_terms, function(term) encode_r_interaction(df_clean, term))

  cb_y <- build_r_learner_callback(ml_y, seed = as.integer(seed) + 11L)
  cb_d <- build_r_learner_callback(ml_d, seed = as.integer(seed) + 29L)
  folds_vec <- as.integer(if (length(n_folds) == 1L) c(n_folds, n_folds) else n_folds[1:2])

  config_list <- list(
    fe_strategy = fe_strategy,
    max_horizon = max_horizon,
    outcome_spec = outcome_spec,
    auto_horizon_embargo = isTRUE(auto_horizon_embargo),
    resampling = resampling,
    k_unit = folds_vec[1L],
    k_time = folds_vec[2L],
    embargo = as.integer(embargo),
    vce = vce,
    n_reps = as.integer(n_reps),
    n_boot = as.integer(n_boot),
    weights = weights,
    alpha = as.double(1.0 - level),
    seed = as.integer(seed),
    ml_y_spec = if (is.character(ml_y)) ml_y else "host_callback",
    ml_d_spec = if (is.character(ml_d)) ml_d else "host_callback"
  )

  raw <- fit_lpdml_r(
    y = y_vec,
    d = d_vec,
    x_mat = x_mat,
    unit_id = unit_codes,
    time_id = time_codes,
    fe_list = fe_list,
    cluster_list = cluster_list,
    r_callback_y = cb_y,
    r_callback_d = cb_d,
    config_list = config_list
  )

  # Map 0-based Rust local indices inside each horizon state back to 1-based rows of `df`.
  if (!is.null(raw$horizons)) {
    raw$horizons <- lapply(raw$horizons, function(st) {
      if (!is.null(st$active_idx)) {
        st$source_rows <- source_rows[as.integer(st$active_idx) + 1L]
      } else {
        st$source_rows <- source_rows[seq_along(st$y_tilde)]
      }
      st
    })
  }

  h_seq <- seq.int(0L, max_horizon)
  h_labels <- paste0("h=", h_seq)
  theta_vec <- as.double(raw$theta)
  se_vec <- as.double(raw$se)
  t_vec <- ifelse(se_vec > 0, theta_vec / se_vec, NA_real_)

  horizons_df <- data.frame(
    horizon = h_seq,
    n_obs = as.integer(raw$n_obs),
    theta = theta_vec,
    se = se_vec,
    t_stat = t_vec,
    p_value = 2.0 * stats::pnorm(-abs(t_vec)),
    pt_lower = as.double(raw$pt_lower),
    pt_upper = as.double(raw$pt_upper),
    sim_lower = as.double(raw$sim_lower),
    sim_upper = as.double(raw$sim_upper),
    r2_y = as.double(raw$r2_y),
    r2_d = as.double(raw$r2_d),
    stringsAsFactors = FALSE
  )

  vcov_mat <- if (!is.null(raw$vcov)) {
    m <- raw$vcov
    dimnames(m) <- list(h_labels, h_labels)
    m
  } else {
    m <- diag(se_vec^2, nrow = length(se_vec), ncol = length(se_vec))
    dimnames(m) <- list(h_labels, h_labels)
    m
  }

  structure(
    list(
      horizons = horizons_df,
      coef = stats::setNames(theta_vec, h_labels),
      se = stats::setNames(se_vec, h_labels),
      vcov = vcov_mat,
      crit_simultaneous = as.double(raw$crit_simultaneous),
      joint_p_value = as.double(raw$joint_p_value),
      min_clusters = as.integer(raw$min_clusters),
      max_horizon = max_horizon,
      outcome_spec = outcome_spec,
      fe_strategy = fe_strategy,
      resampling = resampling,
      vce = vce,
      n_reps = as.integer(n_reps),
      n_boot = as.integer(n_boot),
      weights = weights,
      level = level,
      treatment = parsed$d_var,
      outcome = parsed$y_var,
      x_terms = parsed$x_terms,
      formula = formula,
      id = id,
      cluster = cluster,
      data = df,
      unit_id = unit_codes,
      time_id = time_codes,
      clusters = cluster_list,
      source_rows = source_rows,
      raw = raw,
      call = match.call()
    ),
    class = "paneldml_lpdml"
  )
}

#' @export
coef.paneldml_lpdml <- function(object, ...) {
  object$coef
}

#' @export
vcov.paneldml_lpdml <- function(object, ...) {
  object$vcov
}

#' @export
confint.paneldml_lpdml <- function(object, parm, level = 0.95, type = c("simultaneous", "pointwise"), ...) {
  type <- match.arg(type)
  df <- object$horizons
  mat <- if (type == "simultaneous") {
    cbind(df$sim_lower, df$sim_upper)
  } else {
    cbind(df$pt_lower, df$pt_upper)
  }
  rownames(mat) <- paste0("h=", df$horizon)
  colnames(mat) <- sprintf("%.1f %%", 100 * c((1 - object$level) / 2, 1 - (1 - object$level) / 2))
  if (!missing(parm)) {
    mat <- mat[parm, , drop = FALSE]
  }
  mat
}

#' @export
summary.paneldml_lpdml <- function(object, ...) {
  structure(object, class = "summary.paneldml_lpdml")
}

#' @export
print.summary.paneldml_lpdml <- function(x, digits = 4L, ...) {
  lvl <- round(100 * x$level)
  cat(sprintf(
    "PanelDML Dynamic Local Projections (H = 0..%d | %s | %s)\n",
    x$max_horizon, toupper(x$fe_strategy), x$outcome_spec
  ))
  cat(sprintf(
    "Resampling: %s | VCE: %s | Min Clusters: %d | Wild Boot: %s (B = %d)\n",
    x$resampling, x$vce, x$min_clusters, x$weights, x$n_boot
  ))
  cat(sprintf(
    "Simultaneous sup-t crit: %.4f | Joint IRF p-value (H0: all theta_h = 0): %.4f\n\n",
    x$crit_simultaneous, x$joint_p_value
  ))

  tbl <- x$horizons[, c("horizon", "n_obs", "theta", "se", "t_stat",
                        "pt_lower", "pt_upper", "sim_lower", "sim_upper")]
  num_cols <- setdiff(names(tbl), c("horizon", "n_obs"))
  tbl[num_cols] <- lapply(tbl[num_cols], round, digits = digits)
  names(tbl)[names(tbl) == "pt_lower"]  <- sprintf("pt_%d_lo", lvl)
  names(tbl)[names(tbl) == "pt_upper"]  <- sprintf("pt_%d_hi", lvl)
  names(tbl)[names(tbl) == "sim_lower"] <- sprintf("sim_%d_lo", lvl)
  names(tbl)[names(tbl) == "sim_upper"] <- sprintf("sim_%d_hi", lvl)
  print(tbl, row.names = FALSE)
  invisible(x)
}

#' @export
print.paneldml_lpdml <- function(x, ...) {
  print(summary(x), ...)
}

#' Plot Dynamic Impulse Response Function with Simultaneous Uniform Bands
#'
#' @param x A `paneldml_lpdml` object.
#' @param title Optional character title.
#' @param ylab Optional y-axis label.
#' @return A `ggplot2` object composable with `patchwork`.
#' @export
plot.paneldml_lpdml <- function(x, title = NULL, ylab = NULL, ...) {
  if (!requireNamespace("ggplot2", quietly = TRUE)) {
    stop("Package 'ggplot2' is required for plotting.", call. = FALSE)
  }

  df <- x$horizons
  lvl <- round(100 * x$level)
  ttl <- if (is.null(title)) {
    sprintf("Dynamic Local Projection IRF (Joint p = %.4f, sup-t c = %.2f)",
            x$joint_p_value, x$crit_simultaneous)
  } else {
    title
  }
  yl <- if (is.null(ylab)) {
    sprintf("Cumulative Response of %s to %s", x$outcome, x$treatment)
  } else {
    ylab
  }

  ggplot2::ggplot(df, ggplot2::aes(x = .data$horizon, y = .data$theta)) +
    ggplot2::geom_hline(yintercept = 0, linetype = "dashed", color = "#666666", linewidth = 0.6) +
    ggplot2::geom_ribbon(
      ggplot2::aes(ymin = .data$sim_lower, ymax = .data$sim_upper, fill = "Simultaneous"),
      alpha = 0.16
    ) +
    ggplot2::geom_ribbon(
      ggplot2::aes(ymin = .data$pt_lower, ymax = .data$pt_upper, fill = "Pointwise"),
      alpha = 0.28
    ) +
    ggplot2::geom_line(color = "#1f4e79", linewidth = 0.95) +
    ggplot2::geom_point(color = "#1f4e79", size = 2.6) +
    ggplot2::scale_x_continuous(breaks = df$horizon) +
    ggplot2::scale_fill_manual(
      name = NULL,
      values = c("Simultaneous" = "#1f4e79", "Pointwise" = "#1f4e79"),
      labels = c(
        "Simultaneous" = sprintf("%d%% Simultaneous Uniform Band", lvl),
        "Pointwise" = sprintf("%d%% Pointwise CI", lvl)
      )
    ) +
    ggplot2::labs(
      title = ttl,
      x = "Horizon (h)",
      y = yl
    ) +
    ggplot2::theme_minimal(base_size = 11) +
    ggplot2::theme(legend.position = "bottom", panel.grid.minor = ggplot2::element_blank())
}
