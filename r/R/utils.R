# r/R/utils.R

if (getRversion() >= "2.15.1") {
  utils::globalVariables(c(".data", "idx", "gamma", "sim_lo", "sim_hi", "pw_lo", "pw_hi"))
}

#' @keywords internal
parse_paneldml_formula <- function(formula) {
  if (!inherits(formula, "formula")) {
    stop("`formula` must be a formula of the form `y ~ d | x1 + x2 | fe1 + fe2`.", call. = FALSE)
  }
  fml_str <- paste(trimws(deparse(formula, width.cutoff = 500L)), collapse = " ")
  lhs_rhs <- strsplit(fml_str, "~", fixed = TRUE)[[1L]]
  if (length(lhs_rhs) != 2L) {
    stop("Invalid formula: expected `y ~ d | x_terms | fe_terms`.", call. = FALSE)
  }
  y_var <- trimws(lhs_rhs[1L])
  parts <- trimws(strsplit(lhs_rhs[2L], "|", fixed = TRUE)[[1L]])
  if (length(parts) < 2L || length(parts) > 3L) {
    stop("Formula RHS must have 2 or 3 `|`-separated parts: `d | x_terms [| fe_terms]`.", call. = FALSE)
  }
  d_var <- trimws(parts[1L])
  x_terms <- trimws(strsplit(parts[2L], "+", fixed = TRUE)[[1L]])
  x_terms <- x_terms[nzchar(x_terms)]

  fe_terms <- character(0L)
  fe_fml <- ~ 0
  if (length(parts) == 3L && nzchar(parts[3L])) {
    fe_terms <- trimws(strsplit(parts[3L], "+", fixed = TRUE)[[1L]])
    fe_terms <- fe_terms[nzchar(fe_terms)]
    fe_expr <- gsub("\\^", ":", paste(fe_terms, collapse = " + "))
    fe_fml <- stats::as.formula(paste("~ 0 +", fe_expr))
  }

  list(
    y_var = y_var,
    d_var = d_var,
    x_terms = x_terms,
    fe_terms = fe_terms,
    fe_fml = fe_fml
  )
}

#' @keywords internal
encode_r_factor_zero_based <- function(x) {
  as.integer(factor(x)) - 1L
}

#' @keywords internal
encode_r_interaction <- function(df, term) {
  term_clean <- trimws(term)
  if (grepl("[:^]", term_clean)) {
    vars <- trimws(strsplit(term_clean, "[:^]")[[1L]])
    vars <- vars[nzchar(vars)]
    if (!all(vars %in% names(df))) {
      missing_v <- setdiff(vars, names(df))
      stop(sprintf("Interaction term variable(s) not found in data: %s", paste(missing_v, collapse = ", ")),
           call. = FALSE)
    }
    facs <- lapply(vars, function(v) factor(df[[v]]))
    return(as.integer(interaction(facs, drop = TRUE, lex.order = TRUE)) - 1L)
  }
  if (!term_clean %in% names(df)) {
    stop(sprintf("Term '%s' not found in data.", term_clean), call. = FALSE)
  }
  encode_r_factor_zero_based(df[[term_clean]])
}

#' @keywords internal
.extract_causal_signal <- function(model) {
  if (inherits(model, "paneldml_plpr")) {
    return(list(
      kind = "robinson",
      primary = as.double(model$raw$y_tilde),
      secondary = as.double(model$raw$d_tilde),
      label = "Robinson (PLPR)"
    ))
  }
  if (inherits(model, "paneldml_irm")) {
    return(list(
      kind = "doubly_robust",
      primary = as.double(model$pseudo_outcomes),
      secondary = NULL,
      label = "AIPW (IRM)"
    ))
  }
  stop("CATE / CLAN requires a fitted `paneldml_plpr` or `paneldml_irm` model.", call. = FALSE)
}

#' @keywords internal
.wrap_mlr3_cate_callback <- function(learner) {
  if (is.function(learner)) {
    return(learner)
  }
  build_r_learner_callback(learner)
}
