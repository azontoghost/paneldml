# r/tests/testthat/test-paneldml.R

# ---------------------------------------------------------------------------
# Deterministic Synthetic Panel Generators
# ---------------------------------------------------------------------------

make_twfe_panel <- function(seed = 202601L, n_units = 90L, n_times = 10L, p = 6L) {
  set.seed(seed)
  n <- n_units * n_times
  firm_id  <- rep(seq_len(n_units), each = n_times)
  year     <- rep(seq_len(n_times), times = n_units)
  industry <- ((firm_id - 1L) %% 5L) + 1L

  alpha  <- rnorm(n_units, 0, 1.2)
  gamma  <- rnorm(n_times, 0, 0.8)
  ind_yr <- matrix(rnorm(5L * n_times, 0, 0.5), nrow = 5L, ncol = n_times)

  X <- matrix(rnorm(n * p), nrow = n, ncol = p)
  colnames(X) <- paste0("x", seq_len(p))
  X[, 1L] <- X[, 1L] + 0.55 * alpha[firm_id] + 0.35 * gamma[year]
  X[, 2L] <- X[, 2L] + 0.30 * alpha[firm_id]

  fe_term <- alpha[firm_id] + gamma[year] + ind_yr[cbind(industry, year)]
  d <- 0.7 * X[, 1L] - 0.5 * X[, 2L] + fe_term + rnorm(n, 0, 0.9)
  y <- 1.8 * d + 1.2 * X[, 1L] - 0.6 * X[, 2L] + 0.4 * X[, 3L] + 1.3 * fe_term + rnorm(n, 0, 0.8)

  cbind(data.frame(firm_id = firm_id, year = year, industry = industry, y = y, d = d), as.data.frame(X))
}

make_cre_panel <- function(seed = 202606L, n_units = 90L, n_times = 10L, p = 6L) {
  set.seed(seed)
  n <- n_units * n_times
  firm_id <- rep(seq_len(n_units), each = n_times)
  year    <- rep(seq_len(n_times), times = n_units)

  X <- matrix(rnorm(n * p), nrow = n, ncol = p)
  colnames(X) <- paste0("x", seq_len(p))
  x1_bar <- tapply(X[, 1L], firm_id, mean)
  x2_bar <- tapply(X[, 2L], firm_id, mean)
  alpha  <- as.numeric(0.8 * x1_bar - 0.5 * x2_bar)[firm_id]

  d <- 0.7 * X[, 1L] - 0.5 * X[, 2L] + alpha + rnorm(n, 0, 0.9)
  y <- 1.8 * d + 1.2 * X[, 1L] - 0.6 * X[, 2L] + 0.4 * X[, 3L] + 1.3 * alpha + rnorm(n, 0, 0.8)

  cbind(data.frame(firm_id = firm_id, year = year, y = y, d = d), as.data.frame(X))
}

make_ife_ar1_panel <- function(seed = 202602L, n_units = 60L, n_times = 24L, p = 4L) {
  set.seed(seed)
  n <- n_units * n_times
  unit_id <- rep(seq_len(n_units), each = n_times)
  time_id <- rep(seq_len(n_times), times = n_units)
  X <- matrix(rnorm(n * p), nrow = n, ncol = p)
  colnames(X) <- paste0("x", seq_len(p))

  lam <- matrix(rnorm(n_units * 2L, 0, 1.3), nrow = n_units, ncol = 2L)
  fac <- matrix(0.0, nrow = n_times, ncol = 2L)
  for (t in seq_len(n_times)) {
    prev_f <- if (t > 1L) fac[t - 1L, ] else c(0.0, 0.0)
    fac[t, ] <- 0.80 * prev_f + rnorm(2L, 0, 0.8)
  }
  shock <- as.vector(t(lam %*% t(fac)))

  ar_d <- matrix(0.0, nrow = n_units, ncol = n_times)
  ar_e <- matrix(0.0, nrow = n_units, ncol = n_times)
  for (t in seq_len(n_times)) {
    prev_d <- if (t > 1L) ar_d[, t - 1L] else 0.0
    prev_e <- if (t > 1L) ar_e[, t - 1L] else 0.0
    ar_d[, t] <- 0.70 * prev_d + rnorm(n_units, 0, 0.6)
    ar_e[, t] <- 0.65 * prev_e + rnorm(n_units, 0, 0.4)
  }

  d <- 0.5 * X[, 1L] + 1.1 * shock + as.vector(t(ar_d))
  y <- 1.5 * d + 0.8 * X[, 1L] - 0.4 * X[, 2L] + 1.4 * shock + as.vector(t(ar_e))

  cbind(data.frame(unit_id = unit_id, time_id = time_id, y = y, d = d), as.data.frame(X))
}

make_lpdml_panel <- function(seed = 202603L, n_units = 90L, n_times = 24L) {
  set.seed(seed)
  n <- n_units * n_times
  true_irf <- c(1.5, 1.0, 0.4, 0.0)
  unit_id <- rep(seq_len(n_units), each = n_times)
  time_id <- rep(seq_len(n_times), times = n_units)

  alpha <- rnorm(n_units, 0, 1.0)
  gamma <- rnorm(n_times, 0, 0.7)
  X <- matrix(rnorm(n * 4L), nrow = n, ncol = 4L)
  colnames(X) <- paste0("x", 1:4)

  v <- matrix(rnorm(n_units * n_times), nrow = n_units, ncol = n_times)
  d <- 0.6 * X[, 1L] - 0.3 * X[, 2L] + alpha[unit_id] + gamma[time_id] + as.vector(t(v))

  y_mat <- matrix(0.0, nrow = n_units, ncol = n_times)
  for (t in seq_len(n_times)) {
    dyn <- rep(0.0, n_units)
    for (h in seq_along(true_irf)) {
      lag <- h - 1L
      if (t > lag) dyn <- dyn + true_irf[h] * v[, t - lag]
    }
    y_mat[, t] <- 1.2 * alpha + gamma[t] + dyn + rnorm(n_units, 0, 0.5)
  }
  y <- as.vector(t(y_mat)) + 0.8 * X[, 1L]

  list(
    data = cbind(data.frame(unit_id = unit_id, time_id = time_id, y = y, d = d), as.data.frame(X)),
    true_irf = true_irf
  )
}

make_cate_panel <- function(seed = 202604L, n_units = 110L, n_times = 10L) {
  set.seed(seed)
  n <- n_units * n_times
  unit_id <- rep(seq_len(n_units), each = n_times)
  time_id <- rep(seq_len(n_times), times = n_units)
  alpha <- rnorm(n_units, 0, 0.8)

  X <- matrix(rnorm(n * 4L), nrow = n, ncol = 4L)
  colnames(X) <- paste0("x", 1:4)
  z0 <- rnorm(n)
  z1 <- rnorm(n)

  tau <- 1.5 + 1.2 * z0 - 0.8 * z1
  d <- 0.5 * X[, 1L] + alpha[unit_id] + rnorm(n, 0, 1.0)
  y <- tau * d + 0.9 * X[, 1L] - 0.5 * X[, 2L] + 1.1 * alpha[unit_id] + rnorm(n, 0, 0.6)

  cbind(data.frame(unit_id = unit_id, time_id = time_id, y = y, d = d, z0 = z0, z1 = z1), as.data.frame(X))
}

make_ovb_panel <- function(seed = 202605L, n_units = 110L, n_times = 10L) {
  set.seed(seed)
  n <- n_units * n_times
  unit_id <- rep(seq_len(n_units), each = n_times)
  time_id <- rep(seq_len(n_times), times = n_units)
  x1 <- rnorm(n)
  x2 <- rnorm(n)
  conf <- rnorm(n)

  d <- 0.4 * x1 + 0.8 * conf + rnorm(n)
  y <- 1.0 * d + 0.7 * x1 - 0.5 * x2 + 1.5 * conf + rnorm(n)

  data.frame(unit_id = unit_id, time_id = time_id, y = y, d = d, x1 = x1, x2 = x2)
}

# ---------------------------------------------------------------------------
# 1. PLPR Estimation, S3 Methods, Determinism & Error Handling
# ---------------------------------------------------------------------------

test_that("plpr() recovers theta under within and cre with interaction FE and S3 methods", {
  df_within <- make_twfe_panel()
  df_cre    <- make_cre_panel()

  for (strat in c("within", "cre")) {
    df_cur <- if (strat == "within") df_within else df_cre
    fml <- if (strat == "within") {
      y ~ d | x1 + x2 + x3 + x4 + x5 + x6 | firm_id + industry^year
    } else {
      y ~ d | x1 + x2 + x3 + x4 + x5 + x6 | firm_id + year
    }
    fit <- plpr(
      fml,
      data = df_cur,
      id = c("firm_id", "year"),
      fe_strategy = strat,
      ml_y = "rust_lasso",
      ml_d = "rust_lasso",
      resampling = "two_way_kfold",
      n_folds = c(4L, 2L),
      vce = "cluster",
      cluster = c("firm_id", "year"),
      n_reps = 2L,
      seed = 42L
    )

    expect_s3_class(fit, "paneldml_plpr")
    expect_true(is.finite(fit$theta))
    expect_lt(abs(unname(coef(fit)) - 1.8), 0.16)
    ci <- confint(fit)
    expect_true(ci[1L, 1L] <= 1.8 && 1.8 <= ci[1L, 2L])
    expect_gt(fit$se, 0)
    expect_equal(dim(vcov(fit)), c(1L, 1L))

    s <- summary(fit)
    expect_s3_class(s, "summary.paneldml_plpr")
    expect_output(print(s), "PanelDML PLPR")
  }
})

test_that("plpr() is bit-identical across runs with the same seed and supports HAC VCE", {
  df <- make_twfe_panel()
  f1 <- plpr(
    y ~ d | x1 + x2 + x3 + x4 | firm_id + year,
    data = df, fe_strategy = "within",
    resampling = "two_way_kfold", n_folds = c(4L, 2L),
    vce = "cluster", cluster = c("firm_id", "year"),
    n_reps = 2L, seed = 77L
  )
  f2 <- plpr(
    y ~ d | x1 + x2 + x3 + x4 | firm_id + year,
    data = df, fe_strategy = "within",
    resampling = "two_way_kfold", n_folds = c(4L, 2L),
    vce = "cluster", cluster = c("firm_id", "year"),
    n_reps = 2L, seed = 77L
  )
  expect_identical(f1$theta, f2$theta)
  expect_identical(f1$se, f2$se)

  for (vce_type in c("driscoll_kraay", "newey_west")) {
    fh <- plpr(
      y ~ d | x1 + x2 + x3 + x4 | firm_id + year,
      data = df, fe_strategy = "within",
      resampling = "unit_kfold", n_folds = 4L,
      vce = vce_type, seed = 42L
    )
    expect_true(is.finite(fh$theta))
    expect_gt(fh$se, 0)
    expect_lt(abs(fh$theta - 1.8), 0.20)
  }
})

test_that("plpr() handles missing rows and rejects malformed formulas", {
  df <- make_twfe_panel()
  df$y[c(1L, 8L, 25L)] <- NA_real_

  fit <- plpr(
    y ~ d | x1 + x2 + x3 | firm_id + year,
    data = df, fe_strategy = "within",
    resampling = "unit_kfold", n_folds = 4L, seed = 42L
  )
  expect_equal(fit$n_obs, nrow(df) - 3L)

  expect_error(plpr(y ~ d + x1, data = df), "2 or 3")
  expect_error(plpr(y ~ d | x1 | firm_id, data = df), "id = c")
})

test_that("plpr() integrates Tier 2 mlr3 learners and SuperLearner stacking", {
  skip_if_not_installed("mlr3")
  skip_if_not_installed("mlr3learners")

  df <- make_twfe_panel(n_units = 60L, n_times = 8L, p = 4L)
  lrn_lm <- mlr3::lrn("regr.lm")

  fit <- plpr(
    y ~ d | x1 + x2 + x3 + x4 | firm_id + year,
    data = df, fe_strategy = "cre",
    ml_y = list(lrn_lm, lrn_lm$clone(deep = TRUE)),
    ml_d = lrn_lm,
    resampling = "unit_kfold", n_folds = 4L,
    vce = "cluster", cluster = c("firm_id", "year"),
    seed = 42L
  )
  expect_lt(abs(fit$theta - 1.8), 0.25)
  expect_gt(fit$se, 0)
})

# ---------------------------------------------------------------------------
# 2. Diagnostics (AR(1) + Pesaran CD) & Interactive Fixed Effects
# ---------------------------------------------------------------------------

test_that("panel_diagnostics() flags AR(1) and Pesaran CD and ife removes factor bias", {
  df <- make_ife_ar1_panel()

  twfe <- plpr(
    y ~ d | x1 + x2 + x3 + x4 | unit_id + time_id,
    data = df, fe_strategy = "within",
    resampling = "unit_kfold", n_folds = 4L,
    vce = "cluster", cluster = c("unit_id", "time_id"),
    seed = 42L
  )

  diag <- panel_diagnostics(twfe)
  expect_gt(diag$ar1_treatment$ar1_coef, 0.45)
  expect_gt(abs(diag$ar1_treatment$t_stat), 4.0)
  expect_gt(abs(diag$cd_outcome_eps$cd_stat), 2.58)
  expect_lt(diag$cd_outcome_eps$p_value, 0.01)
  expect_gte(length(diag$recommendations), 2L)

  ife_fit <- plpr(
    y ~ d | x1 + x2 + x3 + x4 | unit_id + time_id,
    data = df, fe_strategy = "ife",
    resampling = "unit_kfold", n_folds = 4L,
    vce = "cluster", cluster = c("unit_id", "time_id"),
    seed = 42L
  )

  expect_gt(abs(twfe$theta - 1.5), 0.35)
  expect_lt(abs(ife_fit$theta - 1.5), 0.20)
})

# ---------------------------------------------------------------------------
# 3. Panel OVB Sensitivity Bounds & Robustness Values
# ---------------------------------------------------------------------------

test_that("ovb_sensitivity() bounds contain true causal effect and order RV > RV_alpha", {
  df <- make_ovb_panel()
  fit <- plpr(
    y ~ d | x1 + x2 | unit_id + time_id,
    data = df, fe_strategy = "none",
    resampling = "unit_kfold", n_folds = 4L,
    vce = "cluster", cluster = "unit_id", seed = 42L
  )
  expect_gt(fit$theta, 1.50)

  sens <- ovb_sensitivity(fit, r2_y = 0.70, r2_d = 0.40, theta_null = 0.0, level = 0.95)
  expect_true(sens$ci_lower < sens$bound_lower && sens$bound_lower <= 1.0)
  expect_true(1.0 <= sens$bound_upper && sens$bound_upper < sens$ci_upper)
  expect_gt(sens$robustness_value, sens$robustness_value_alpha)
  expect_gt(sens$robustness_value_alpha, 0.25)
})

# ---------------------------------------------------------------------------
# 4. Dynamic Local Projection DML (LPDML) with Simultaneous Bands
# ---------------------------------------------------------------------------

test_that("lpdml() recovers dynamic IRF and simultaneous bands cover true path", {
  sim <- make_lpdml_panel()
  lp <- lpdml(
    y ~ d | x1 + x2 + x3 + x4 | unit_id + time_id,
    data = sim$data,
    fe_strategy = "within",
    max_horizon = 3L,
    outcome_spec = "long_difference",
    resampling = "unit_kfold",
    n_folds = 4L,
    vce = "cluster",
    cluster = c("unit_id", "time_id"),
    n_boot = 600L,
    weights = "mammen",
    seed = 42L
  )

  expect_equal(nrow(lp$horizons), 4L)
  expect_lt(lp$joint_p_value, 0.01)

  for (h in seq_along(sim$true_irf)) {
    row <- lp$horizons[h, ]
    truth <- sim$true_irf[h]
    expect_lt(abs(row$theta - truth), 0.22)
    expect_true(row$sim_lower <= row$pt_lower && row$pt_upper <= row$sim_upper)
  }
  expect_gte(sum(lp$horizons$sim_lower <= sim$true_irf & sim$true_irf <= lp$horizons$sim_upper), 2L)
})

# ---------------------------------------------------------------------------
# 5. CATE_Panel: Moderator BLP, GATES, CLAN & ggplot2 Plotting
# ---------------------------------------------------------------------------

test_that("cate_blp(), cate_gates(), clan(), and ggplot2 S3 plots work end-to-end", {
  df <- make_cate_panel()
  fit <- plpr(
    y ~ d | x1 + x2 + x3 + x4 | unit_id + time_id,
    data = df, fe_strategy = "within",
    resampling = "unit_kfold", n_folds = 4L,
    vce = "cluster", cluster = c("unit_id", "time_id"),
    seed = 42L
  )

  # 1. Moderator BLP: tau(Z) = 1.5 + 1.2 * z0 - 0.8 * z1
  blp <- cate_blp(fit, moderators = ~ z0 + z1, n_boot = 600L, weights = "mammen", seed = 42L)
  expect_s3_class(blp, "paneldml_cate_blp")
  expect_equal(names(coef(blp)), c("(Intercept)", "z0", "z1"))
  expect_lt(abs(unname(coef(blp)["(Intercept)"]) - 1.5), 0.16)
  expect_lt(abs(unname(coef(blp)["z0"]) - 1.2), 0.18)
  expect_lt(abs(unname(coef(blp)["z1"]) - (-0.8)), 0.18)
  expect_lt(blp$joint_het_p, 0.01)

  ci_sim <- confint(blp, simultaneous = TRUE)
  ci_pt  <- confint(blp, simultaneous = FALSE)
  expect_true(all(ci_sim[, 1L] <= ci_pt[, 1L] & ci_sim[, 2L] >= ci_pt[, 2L]))
  expect_output(print(summary(blp)), "paneldml CATE BLP")

  # 2. Sorted GATES + BLP Calibration + CLAN
  gates <- cate_gates(
    fit, features = ~ z0 + z1 + x1 + x2,
    n_groups = 4L, n_boot = 600L, weights = "mammen", seed = 42L
  )
  expect_s3_class(gates, "paneldml_cate_gates")
  expect_equal(length(gates$group_gamma), 4L)
  expect_lt(abs(gates$blp_ate - 1.5), 0.25)
  expect_gt(gates$blp_het, 0.50)
  expect_lt(gates$blp_het_p, 0.01)
  expect_lt(gates$joint_het_p, 0.01)
  expect_gt(gates$top_minus_bottom, 2.0)
  expect_lt(gates$top_minus_bottom_p, 0.01)
  expect_true(all(diff(gates$group_gamma) > 0))
  expect_output(print(summary(gates)), "paneldml CATE GATES")

  clan_tbl <- clan(gates, variables = c("z0", "z1"))
  expect_gt(clan_tbl$diff[clan_tbl$variable == "z0"], 1.2)
  expect_lt(clan_tbl$diff[clan_tbl$variable == "z1"], -0.7)

  # 3. ggplot2 S3 plotting smoke tests
  skip_if_not_installed("ggplot2")
  p_gates <- plot(gates)
  expect_s3_class(p_gates, "ggplot")
})
