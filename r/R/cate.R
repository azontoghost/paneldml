# r/R/cate.R

#' Extract aligned moderator or proxy feature matrix from formula or character vector
.extract_cate_matrix <- function(spec, data, source_idx = NULL, expected_n = NULL) {
  if (inherits(spec, "formula")) {
    mm <- stats::model.matrix(spec, data = data)
    if ("(Intercept)" %in% colnames(mm)) {
      mm <- mm[, setdiff(colnames(mm), "(Intercept)"), drop = FALSE]
    }
  } else if (is.character(spec)) {
    mm <- as.matrix(data[, spec, drop = FALSE])
  } else {
    stop("moderators/features must be a one-sided formula (~ x1 + x2) or character vector.", call. = FALSE)
  }
  storage.mode(mm) <- "double"
  if (!is.null(source_idx) && nrow(mm) != expected_n) {
    mm <- mm[source_idx, , drop = FALSE]
  }
  if (nrow(mm) != expected_n) {
    stop(sprintf("Row mismatch: external data has %d rows, model expects %d.", nrow(mm), expected_n), call. = FALSE)
  }
  mm
}

#' Moderator Best Linear Predictor (BLP) of Panel CATE
#' @export
cate_blp <- function(model,
                     moderators,
                     data = model$data,
                     center_moderators = TRUE,
                     n_boot = 2000L,
                     weights = c("mammen", "rademacher"),
                     alpha = 0.05,
                     seed = 42L) {
  weights <- match.arg(weights)
  sig <- .extract_causal_signal(model)
  mod_mat <- .extract_cate_matrix(moderators, data, model$source_indices, length(sig$primary))

  raw <- estimate_moderator_blp_r(
    signal_kind       = sig$kind,
    primary           = sig$primary,
    secondary         = sig$secondary,
    moderators        = mod_mat,
    clusters          = model$clusters,
    center_moderators = isTRUE(center_moderators),
    n_boot            = as.integer(n_boot),
    weights           = weights,
    alpha             = as.numeric(alpha),
    seed              = as.numeric(seed)
  )
  term_names <- c("(Intercept)", colnames(mod_mat))
  names(raw$coef) <- term_names
  names(raw$se) <- term_names
  rownames(raw$vcov) <- colnames(raw$vcov) <- term_names
  raw$terms <- term_names
  raw$signal_label <- sig$label
  structure(raw, class = "paneldml_cate_blp")
}

#' Sorted Group Average Treatment Effects (GATES)
#' @export
cate_gates <- function(model,
                       features = model$x_cols,
                       data = model$data,
                       learner = "rust_lasso",
                       n_groups = 5L,
                       n_folds = 5L,
                       resampling = c("unit_kfold", "block_time_kfold", "two_way_kfold"),
                       n_boot = 2000L,
                       weights = c("mammen", "rademacher"),
                       alpha = 0.05,
                       seed = 42L) {
  resampling <- match.arg(resampling)
  weights <- match.arg(weights)
  sig <- .extract_causal_signal(model)
  x_mat <- .extract_cate_matrix(features, data, model$source_indices, length(sig$primary))

  is_host <- !is.character(learner)
  host_cb <- if (is_host) .wrap_mlr3_cate_callback(learner) else NULL
  l_kind  <- if (is_host) "host" else learner

  raw <- estimate_gates_r(
    signal_kind   = sig$kind,
    primary       = sig$primary,
    secondary     = sig$secondary,
    x_features    = x_mat,
    unit_id       = model$unit_id,
    time_id       = model$time_id,
    clusters      = model$clusters,
    n_groups      = as.integer(n_groups),
    n_folds       = as.integer(n_folds),
    resampling    = resampling,
    learner_kind  = l_kind,
    host_callback = host_cb,
    n_boot        = as.integer(n_boot),
    weights       = weights,
    alpha         = as.numeric(alpha),
    seed          = as.numeric(seed)
  )
  raw$data <- data
  raw$source_indices <- model$source_indices
  structure(raw, class = "paneldml_cate_gates")
}

#' Classification Analysis (CLAN) comparing top and bottom GATES groups
#' @export
clan <- function(gates, variables, data = gates$data, groups = c(1L, length(gates$group_gamma))) {
  stopifnot(inherits(gates, "paneldml_cate_gates"))
  mat <- .extract_cate_matrix(variables, data, gates$source_indices, length(gates$group_assignments))
  g_lo <- gates$group_assignments == (groups[1L] - 1L)
  g_hi <- gates$group_assignments == (groups[2L] - 1L)
  do.call(rbind, lapply(colnames(mat), function(nm) {
    v_lo <- mat[g_lo, nm]; v_hi <- mat[g_hi, nm]
    diff <- mean(v_hi) - mean(v_lo)
    se   <- sqrt(stats::var(v_hi) / length(v_hi) + stats::var(v_lo) / length(v_lo))
    data.frame(variable = nm, mean_low = mean(v_lo), mean_high = mean(v_hi), diff = diff, se = se, z = diff / se)
  }))
}

#' S3 Methods & Composable ggplot2 Visualization (compatible with patchwork)
#' @export
coef.paneldml_cate_blp    <- function(object, ...) object$coef
#' @export
vcov.paneldml_cate_blp    <- function(object, ...) object$vcov
#' @export
confint.paneldml_cate_blp <- function(object, parm, level = 0.95, simultaneous = TRUE, ...) {
  lo <- if (simultaneous) object$ci_lower_sim else object$ci_lower_pw
  hi <- if (simultaneous) object$ci_upper_sim else object$ci_upper_pw
  cbind(lower = lo, upper = hi)
}
#' @export
print.paneldml_cate_blp <- function(x, ...) {
  cat(sprintf("paneldml CATE BLP (%s): joint_het_p = %.4g\n", x$signal_label, x$joint_het_p))
  print(round(cbind(coef = x$coef, se = x$se), 5))
  invisible(x)
}
#' @export
summary.paneldml_cate_blp <- function(object, ...) {
  print(object)
  invisible(object)
}
#' @export
coef.paneldml_cate_gates <- function(object, ...) object$group_gamma
#' @export
vcov.paneldml_cate_gates <- function(object, ...) diag(object$group_se^2, nrow = length(object$group_se))
#' @export
confint.paneldml_cate_gates <- function(object, parm, level = 0.95, simultaneous = TRUE, ...) {
  lo <- if (simultaneous) object$ci_lower_sim else object$ci_lower_pw
  hi <- if (simultaneous) object$ci_upper_sim else object$ci_upper_pw
  cbind(lower = lo, upper = hi)
}
#' @export
print.paneldml_cate_gates <- function(x, ...) {
  cat(sprintf("paneldml CATE GATES (G=%d): top-bottom = %.5f (SE = %.5f, p = %.4g)\n",
              length(x$group_gamma), x$top_minus_bottom, x$top_minus_bottom_se, x$top_minus_bottom_p))
  invisible(x)
}
#' @export
summary.paneldml_cate_gates <- function(object, ...) {
  print(object)
  invisible(object)
}

#' @export
plot.paneldml_cate_gates <- function(x, ...) {
  if (!requireNamespace("ggplot2", quietly = TRUE)) stop("Install ggplot2 to plot GATES.", call. = FALSE)
  df <- data.frame(
    group   = factor(paste0("Quantile\nG", seq_along(x$group_gamma)),
                     levels = paste0("Quantile\nG", seq_along(x$group_gamma))),
    idx     = seq_along(x$group_gamma),
    gamma   = x$group_gamma,
    pw_lo   = x$ci_lower_pw,  pw_hi  = x$ci_upper_pw,
    sim_lo  = x$ci_lower_sim, sim_hi = x$ci_upper_sim
  )
  ggplot2::ggplot(df, ggplot2::aes(x = idx, y = gamma)) +
    ggplot2::geom_ribbon(ggplot2::aes(ymin = sim_lo, ymax = sim_hi, fill = "95% Simultaneous (sup-t)"), alpha = 0.55) +
    ggplot2::geom_ribbon(ggplot2::aes(ymin = pw_lo,  ymax = pw_hi,  fill = "95% Pointwise"),            alpha = 0.22) +
    ggplot2::geom_hline(yintercept = x$blp_ate, linetype = "dashed", color = "#b07d2b", linewidth = 0.75) +
    ggplot2::geom_line(color = "#1d4e89", linewidth = 0.95) +
    ggplot2::geom_point(shape = 21, fill = "#ffffff", color = "#1d4e89", size = 2.8, stroke = 1.2) +
    ggplot2::scale_x_continuous(breaks = df$idx, labels = df$group) +
    ggplot2::scale_fill_manual(values = c("95% Simultaneous (sup-t)" = "#c5d7ea", "95% Pointwise" = "#1d4e89")) +
    ggplot2::labs(
      tag      = "PANELDML  |  SECTION 05  |  SORTED GATES PROFILE",
      title    = "Sorted Group Average Treatment Effects (GATES)",
      subtitle = sprintf("Top-minus-bottom G%d - G1 = %+.3f (p = %.4f) | Overall BLP ATE = %+.3f",
                         nrow(df), x$top_minus_bottom, x$top_minus_bottom_p, x$blp_ate),
      caption  = "Source: paneldml CATE engine  |  Two-Way Clustered Wild Multiplier sup-t Bands",
      x = "Predicted CATE Quantile Group", y = "Subgroup Treatment Effect", fill = NULL
    ) +
    ggplot2::theme_minimal(base_size = 11) +
    ggplot2::theme(
      plot.background   = ggplot2::element_rect(fill = "#ffffff", color = NA),
      panel.background  = ggplot2::element_rect(fill = "#ffffff", color = NA),
      panel.grid.major.x = ggplot2::element_blank(),
      panel.grid.minor  = ggplot2::element_blank(),
      panel.grid.major.y = ggplot2::element_line(color = "#e2e8f0", linewidth = 0.45),
      axis.line         = ggplot2::element_line(color = "#94a3b8", linewidth = 0.55),
      plot.tag          = ggplot2::element_text(color = "#9a7332", face = "bold", size = 8.5, hjust = 0),
      plot.tag.position = c(0.01, 0.99),
      plot.title        = ggplot2::element_text(family = "serif", face = "bold", size = 16, color = "#0f172a"),
      plot.subtitle     = ggplot2::element_text(color = "#475569", size = 9.5, margin = ggplot2::margin(b = 10)),
      plot.caption      = ggplot2::element_text(color = "#64748b", size = 7.6),
      legend.position   = "top",
      legend.background = ggplot2::element_rect(fill = "#ffffff", color = "#d6d3cb", linewidth = 0.4)
    )
}
