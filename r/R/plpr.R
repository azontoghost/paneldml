# r/R/plpr.R

#' Partially Linear Panel Regression (PLPR) via Panel-Native Double ML
#' @param formula Three-part formula `y ~ d | x1 + x2 | fe1 + fe2^fe3`.
#' @export
plpr <- function(
    formula, data, id = NULL,
    fe_strategy = c("cre", "within", "cre_twoway", "ife", "none"),
    ml_y = "rust_lasso", ml_d = "rust_lasso",
    resampling = c("two_way_kfold", "unit_kfold", "block_time_kfold"),
    n_folds = c(5L, 5L), embargo = 0L,
    vce = c("cluster", "driscoll_kraay", "newey_west"),
    cluster = NULL, n_reps = 1L, seed = 42L
) {
  fe_strategy <- match.arg(fe_strategy)
  resampling  <- match.arg(resampling)
  vce         <- match.arg(vce)

  df     <- as.data.frame(data)
  parsed <- parse_paneldml_formula(formula)

  if (is.null(id)) {
    main_fes <- parsed$fe_terms[!grepl("[:^]", parsed$fe_terms)]
    if (length(main_fes) < 2L)
      stop("Provide `id = c('unit', 'time')` or >= 2 main FE terms in `formula`.", call. = FALSE)
    id <- main_fes[1:2]
  }
  stopifnot(length(id) == 2L, all(id %in% names(df)))

  x_fml   <- stats::as.formula(paste("~ 0 +", paste(parsed$x_terms, collapse = " + ")))
  mf_vars <- unique(c(parsed$y_var, parsed$d_var, all.vars(x_fml), id, all.vars(parsed$fe_fml), cluster))
  mf_vars <- mf_vars[mf_vars %in% names(df)]

  complete_mask <- stats::complete.cases(df[, mf_vars, drop = FALSE])
  source_rows <- which(complete_mask)
  df_clean <- df[source_rows, , drop = FALSE]
  y_vec    <- as.double(df_clean[[parsed$y_var]])
  d_vec    <- as.double(df_clean[[parsed$d_var]])
  x_mat    <- stats::model.matrix(x_fml, data = df_clean)
  storage.mode(x_mat) <- "double"

  unit_codes   <- as.integer(factor(df_clean[[id[1L]]])) - 1L
  time_codes   <- as.integer(factor(df_clean[[id[2L]]])) - 1L
  fe_list      <- lapply(parsed$fe_terms, function(term) encode_r_interaction(df_clean, term))
  cl_terms     <- if (is.null(cluster)) id[1L] else cluster
  cluster_list <- lapply(cl_terms, function(term) encode_r_interaction(df_clean, term))

  cb_y <- build_r_learner_callback(ml_y, seed = as.integer(seed) + 11L)
  cb_d <- build_r_learner_callback(ml_d, seed = as.integer(seed) + 29L)
  folds_vec <- as.integer(if (length(n_folds) == 1L) c(n_folds, n_folds) else n_folds[1:2])

  raw <- fit_plpr_r(
    y = y_vec, d = d_vec, x_mat = x_mat,
    unit_id = unit_codes, time_id = time_codes,
    fe_list = fe_list, cluster_list = cluster_list,
    r_callback_y = cb_y, r_callback_d = cb_d,
    config_list = list(
      fe_strategy = fe_strategy, resampling = resampling,
      k_unit = folds_vec[1L], k_time = folds_vec[2L], embargo = as.integer(embargo),
      vce = vce, n_reps = as.integer(n_reps), seed = as.integer(seed),
      ml_y_spec = if (is.character(ml_y)) ml_y else "host_callback",
      ml_d_spec = if (is.character(ml_d)) ml_d else "host_callback"
    )
  )

  structure(
    list(
      theta = raw$theta, se = raw$se, t_stat = raw$t_stat,
      vcov = matrix(raw$se^2, nrow = 1L, ncol = 1L, dimnames = list(parsed$d_var, parsed$d_var)),
      min_clusters = raw$min_clusters, r2_y = raw$r2_y, r2_d = raw$r2_d,
      rmse_y = raw$rmse_y, rmse_d = raw$rmse_d, n_obs = length(y_vec),
      treatment = parsed$d_var, outcome = parsed$y_var,
      fe_strategy = fe_strategy, resampling = resampling, vce = vce,
      n_reps = as.integer(n_reps), raw = raw, call = match.call(),
      data = df, source_rows = source_rows, source_indices = source_rows,
      formula = formula, x_terms = parsed$x_terms, x_cols = parsed$x_terms,
      unit_id = unit_codes, time_id = time_codes, clusters = cluster_list
    ),
    class = "paneldml_plpr"
  )
}

build_r_learner_callback <- function(spec, cv_folds = 5L, seed = 42L) {
  if (is.character(spec)) return(NULL)
  learners <- if (inherits(spec, "Learner")) list(spec) else as.list(spec)
  function(x_tr, y_tr, x_te) {
    colnames(x_tr) <- paste0("v", seq_len(ncol(x_tr)))
    colnames(x_te) <- colnames(x_tr)
    df_tr <- data.frame(x_tr, .target = y_tr)
    df_te <- data.frame(x_te)
    task_tr <- mlr3::TaskRegr$new(id = "pdml_fold", backend = df_tr, target = ".target")
    if (length(learners) == 1L) {
      m <- learners[[1L]]$clone(deep = TRUE); m$train(task_tr)
      return(as.double(m$predict_newdata(df_te)$response))
    }
    n <- nrow(df_tr); m_cnt <- length(learners); set.seed(seed)
    fold_ids <- sample(rep(seq_len(cv_folds), length.out = n))
    meta_z <- matrix(0.0, nrow = n, ncol = m_cnt)
    for (v in seq_len(cv_folds)) {
      tr_rows <- which(fold_ids != v); va_rows <- which(fold_ids == v)
      for (j in seq_len(m_cnt)) {
        m <- learners[[j]]$clone(deep = TRUE); m$train(task_tr, row_ids = tr_rows)
        meta_z[va_rows, j] <- as.double(m$predict(task_tr, row_ids = va_rows)$response)
      }
    }
    weights <- solve_superlearner_weights_r(meta_z, y_tr, TRUE)
    pred_out <- numeric(nrow(df_te))
    for (j in seq_len(m_cnt)) if (weights[j] > 0.0) {
      m <- learners[[j]]$clone(deep = TRUE); m$train(task_tr)
      pred_out <- pred_out + weights[j] * as.double(m$predict_newdata(df_te)$response)
    }
    as.double(pred_out)
  }
}

#' @export
coef.paneldml_plpr <- function(object, ...) stats::setNames(object$theta, object$treatment)
#' @export
vcov.paneldml_plpr <- function(object, ...) object$vcov
#' @export
confint.paneldml_plpr <- function(object, parm, level = 0.95, ...) {
  z <- stats::qnorm(1 - (1 - level) / 2)
  matrix(c(object$theta - z * object$se, object$theta + z * object$se), nrow = 1L,
         dimnames = list(object$treatment, sprintf("%.1f %%", 100 * c((1 - level)/2, 1 - (1 - level)/2))))
}
#' @export
print.paneldml_plpr <- function(x, ...) {
  cat(sprintf("paneldml PLPR (%s, %s, VCE=%s): theta[%s] = %.5f (SE = %.5f, n = %d)\n",
              x$fe_strategy, x$resampling, x$vce, x$treatment, x$theta, x$se, x$n_obs))
  invisible(x)
}
#' @export
summary.paneldml_plpr <- function(object, ...) {
  structure(object, class = "summary.paneldml_plpr")
}
#' @export
print.summary.paneldml_plpr <- function(x, ...) {
  cat(sprintf("PanelDML PLPR (%s, %s, VCE=%s): theta[%s] = %.5f (SE = %.5f, n = %d)\n",
              x$fe_strategy, x$resampling, x$vce, x$treatment, x$theta, x$se, x$n_obs))
  invisible(x)
}
